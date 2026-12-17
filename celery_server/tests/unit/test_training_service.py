"""Worker training loop against a fake API server (the worker has no database)."""

import asyncio
import time

import pytest

from infrastructure.messaging.api_client import (
    ClaimedDocument,
    ClaimedJob,
    JobNotOwnedError,
    TrainingApiUnavailableError,
)
from modules.chatbots.training import TrainingService
from modules.document_processing.parsers import ParsedDocument
from modules.embeddings.base import EmbeddingMetadata
from shared.config.config import Settings
from shared.schemas.models import TenantContext


class FakeStorage:
    async def download(self, key: str) -> bytes:
        return b"input text"


class FakeParserRegistry:
    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        if filename.endswith(".bad"):
            raise ValueError("unsupported fixture")
        return ParsedDocument("This is a parsed training document. " * 20, {"extension": ".txt"})


class FakeEmbeddingProvider:
    @property
    def metadata(self):
        return EmbeddingMetadata("fake", "test-embedding-model", 2)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(index + 1)] for index, _ in enumerate(texts)]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 1.0]


class FakeVectorStore:
    def __init__(self) -> None:
        self.points: dict[str, dict] = {}
        self.deleted: list[str] = []

    async def delete_upload(self, context: TenantContext, chatbot_id: str, upload_id: str) -> None:
        self.deleted.append(upload_id)
        self.points = {
            key: value
            for key, value in self.points.items()
            if not (value["chatbot_id"] == chatbot_id and value["upload_id"] == upload_id)
        }

    async def upsert(self, context: TenantContext, chunks, vectors) -> tuple[str, ...]:
        ids = []
        for chunk, _vector in zip(chunks, vectors):
            point_id = f"{chunk.metadata['upload_id']}:{chunk.index}:{chunk.metadata['source_name']}"
            self.points[point_id] = dict(chunk.metadata)
            ids.append(point_id)
        return tuple(ids)


class FakeAgenticSelector:
    async def select_boundaries(self, sentences: list[str]) -> list[int]:
        return []


class FakeApi:
    """Records worker callbacks like the API server's internal routes would receive them."""

    def __init__(self, job: ClaimedJob | None, *, cancel_after_processing: int | None = None) -> None:
        self.job = job
        self.calls: list[tuple] = []
        self.completed: dict[str, list[dict]] = {}
        self.failed: dict[str, str] = {}
        self.finished: tuple[str, str | None] | None = None
        self.cancel_after_processing = cancel_after_processing
        self.fail_completed_with: Exception | None = None
        self.fail_processing_with: Exception | None = None

    async def claim(self, job_id: str, *, worker_id: str):
        self.calls.append(("claim", job_id))
        return self.job

    async def heartbeat(self, job_id: str) -> bool:
        return False

    async def document_processing(self, job_id: str, job_document_id: str) -> bool:
        self.calls.append(("processing", job_document_id))
        if self.fail_processing_with is not None:
            raise self.fail_processing_with
        processed = sum(1 for call in self.calls if call[0] == "processing")
        return self.cancel_after_processing is not None and processed >= self.cancel_after_processing

    async def document_completed(self, job_id: str, job_document_id: str, chunks) -> bool:
        if self.fail_completed_with is not None:
            raise self.fail_completed_with
        self.calls.append(("completed", job_document_id))
        self.completed[job_document_id] = chunks
        return False

    async def document_failed(self, job_id: str, job_document_id: str, failure_code: str) -> bool:
        self.calls.append(("failed", job_document_id))
        self.failed[job_document_id] = failure_code
        return False

    async def finish(self, job_id: str, outcome: str, error_code: str | None = None) -> str:
        self.calls.append(("finish", outcome))
        self.finished = (outcome, error_code)
        return outcome


def _document(job_document_id: str, filename: str = "guide.txt", storage_key: str | None = "tenants/t/documents/x") -> ClaimedDocument:
    return ClaimedDocument(
        job_document_id=job_document_id,
        upload_id=f"upload-{job_document_id}",
        filename=filename,
        source_type="file",
        storage_key=storage_key,
    )


def _job(*documents: ClaimedDocument) -> ClaimedJob:
    return ClaimedJob(
        job_id="job-1",
        tenant_id="tenant-owner",
        user_id="owner",
        chatbot_id="chatbot-owner",
        strategy_config={"strategy": "recursive", "chunk_size": 120, "overlap": 20},
        total_documents=len(documents),
        documents=tuple(documents),
    )


def _service(vectors: FakeVectorStore | None = None) -> TrainingService:
    return TrainingService(
        FakeStorage(),
        config=Settings(TRAINING_HEARTBEAT_INTERVAL_SECONDS=300),
        parser_registry=FakeParserRegistry(),
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=vectors or FakeVectorStore(),
        agentic_selector=FakeAgenticSelector(),
    )


def _run(service: TrainingService, api: FakeApi) -> str:
    return asyncio.run(service.run_job("job-1", api, worker_id="worker-test"))


def test_training_job_parses_chunks_embeds_and_reports_success():
    vectors = FakeVectorStore()
    api = FakeApi(_job(_document("doc-1")))

    outcome = _run(_service(vectors), api)

    assert outcome == "finished"
    assert api.finished == ("finished", None)
    chunks = api.completed["doc-1"]
    assert len(chunks) == len(vectors.points) > 0
    assert all(chunk["embedding_model"] == "test-embedding-model" for chunk in chunks)
    assert all(chunk["tenant_id"] == "tenant-owner" and chunk["user_id"] == "owner" for chunk in chunks)


def test_parse_failure_is_reported_and_job_still_finishes():
    api = FakeApi(_job(_document("doc-1", filename="broken.bad")))

    outcome = _run(_service(), api)

    assert outcome == "finished"
    assert api.failed == {"doc-1": "invalid_training_data"}
    assert api.finished == ("finished", None)


def test_training_continues_to_next_document_after_one_document_fails():
    api = FakeApi(_job(_document("doc-bad", filename="broken.bad"), _document("doc-good")))

    _run(_service(), api)

    assert api.failed == {"doc-bad": "invalid_training_data"}
    assert set(api.completed) == {"doc-good"}
    assert api.finished == ("finished", None)


def test_missing_storage_key_fails_document_as_upload_unavailable():
    api = FakeApi(_job(_document("doc-1", storage_key=None)))

    _run(_service(), api)

    assert api.failed == {"doc-1": "upload_unavailable"}


def test_job_not_claimable_does_nothing():
    api = FakeApi(None)

    assert _run(_service(), api) == "skipped"
    assert api.calls == [("claim", "job-1")]


def test_cancel_request_stops_before_next_document_and_reports_cancelled():
    vectors = FakeVectorStore()
    api = FakeApi(_job(_document("doc-1"), _document("doc-2")), cancel_after_processing=2)

    outcome = _run(_service(vectors), api)

    assert outcome == "cancelled"
    assert set(api.completed) == {"doc-1"}
    assert "doc-2" not in api.failed
    assert api.finished == ("cancelled", None)
    # The second document's partial vectors were cleaned up; the first one stays trained.
    assert any(point["upload_id"] == "upload-doc-1" for point in vectors.points.values())
    assert not any(point["upload_id"] == "upload-doc-2" for point in vectors.points.values())


def test_api_outage_is_raised_for_celery_retry_and_cleans_partial_vectors():
    vectors = FakeVectorStore()
    api = FakeApi(_job(_document("doc-1")))
    api.fail_completed_with = TrainingApiUnavailableError("down")

    with pytest.raises(TrainingApiUnavailableError):
        _run(_service(vectors), api)

    assert api.finished is None
    assert vectors.points == {}


def test_job_taken_by_another_task_stops_without_touching_vectors():
    vectors = FakeVectorStore()
    api = FakeApi(_job(_document("doc-1")))
    api.fail_processing_with = JobNotOwnedError("job_not_owned")

    assert _run(_service(vectors), api) == "lost"
    assert api.finished is None
    assert vectors.deleted == []


class SlowParserRegistry(FakeParserRegistry):
    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        if filename.startswith("slow"):
            await asyncio.sleep(30)
        return await super().parse(filename, content)


class HeartbeatApi(FakeApi):
    def __init__(self, job, *, cancel: bool = False, lost: bool = False) -> None:
        super().__init__(job)
        self.cancel = cancel
        self.lost = lost

    async def heartbeat(self, job_id: str) -> bool:
        if self.lost:
            raise JobNotOwnedError("job_not_owned")
        return self.cancel


def _fast_heartbeat_service(vectors: FakeVectorStore) -> TrainingService:
    service = _service(vectors)
    service._parsers = SlowParserRegistry()
    service._document_pipeline._parsers = service._parsers
    service._config.TRAINING_HEARTBEAT_INTERVAL_SECONDS = 0.05
    return service


def test_cancel_interrupts_a_long_running_document():
    vectors = FakeVectorStore()
    api = HeartbeatApi(_job(_document("doc-slow", filename="slow.txt")), cancel=True)

    started = time.monotonic()
    outcome = _run(_fast_heartbeat_service(vectors), api)

    assert outcome == "cancelled"
    assert time.monotonic() - started < 5
    assert api.finished == ("cancelled", None)
    assert api.completed == {} and api.failed == {}
    assert vectors.deleted.count("upload-doc-slow") == 2  # before processing + cleanup after interrupt


def test_takeover_detected_by_heartbeat_interrupts_document_without_cleanup():
    vectors = FakeVectorStore()
    api = HeartbeatApi(_job(_document("doc-slow", filename="slow.txt")), lost=True)

    started = time.monotonic()
    outcome = _run(_fast_heartbeat_service(vectors), api)

    assert outcome == "lost"
    assert time.monotonic() - started < 5
    assert api.finished is None
    assert vectors.deleted == ["upload-doc-slow"]  # only the pre-processing delete
