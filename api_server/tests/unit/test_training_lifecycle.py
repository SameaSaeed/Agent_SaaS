"""Training job lifecycle across the public API and the internal Celery-server callbacks."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import app
from app.dependencies import get_db_session
from app.factories import get_job_dispatcher, get_training_service
from infrastructure.database.training_models import (
    ChatbotDocumentRecord,
    TrainingChunkRecord,
    TrainingJobDocumentRecord,
    TrainingJobRecord,
)
from infrastructure.database.upload_models import Base, UploadRecord
from modules.chatbots.training import TrainingService
from shared.config.config import settings

TOKEN = {"X-Internal-Token": "test-internal-token"}
OWNER = "userid=owner&role=admin"


class FakeDispatcher:
    def __init__(self) -> None:
        self.jobs: list[str] = []
        self.broker_down = False

    def dispatch_training_job(self, job_id: str) -> str:
        if self.broker_down:
            raise ConnectionError("redis down")
        self.jobs.append(job_id)
        return f"task-sent-{len(self.jobs)}"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "development")
    monkeypatch.setattr(settings, "INTERNAL_API_TOKEN", "test-internal-token")
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    dispatcher = FakeDispatcher()
    original = app.dependency_overrides.copy()
    app.dependency_overrides[get_db_session] = lambda: session
    app.dependency_overrides[get_training_service] = lambda: TrainingService(dispatcher)
    app.dependency_overrides[get_job_dispatcher] = lambda: dispatcher
    try:
        yield TestClient(app), session, dispatcher
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original)
        session.close()
        engine.dispose()


def _add_upload(session: Session, upload_id: str, user_id: str = "owner") -> None:
    now = datetime.now(timezone.utc)
    session.add(
        UploadRecord(
            id=upload_id,
            tenant_id=f"user-{user_id}",
            user_id=user_id,
            source_type="file",
            filename=f"{upload_id}.txt",
            content_type="text/plain",
            size_bytes=12,
            storage_key=f"tenants/user-{user_id}/documents/{upload_id}",
            status="completed",
            created_at=now,
            updated_at=now,
        )
    )
    session.commit()


def _train(client: TestClient) -> str:
    response = client.post("/api/v1/train", json={"userid": "owner", "role": "admin"})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def _claim(client: TestClient, job_id: str, task_id: str = "task-1"):
    return client.post(
        f"/internal/v1/training/jobs/{job_id}/claim",
        json={"task_id": task_id, "worker_id": "worker-a"},
        headers=TOKEN,
    )


def _chunk(index: int = 0) -> dict:
    return {
        "tenant_id": "user-owner",
        "user_id": "owner",
        "source_name": "",
        "chunk_index": index,
        "content": "hello",
        "metadata": {"k": "v"},
        "embedding_model": "test-model",
        "vector_id": f"00000000-0000-0000-0000-00000000000{index}",
    }


def _post(client: TestClient, path: str, body: dict):
    return client.post(f"/internal/v1/training/jobs{path}", json=body, headers=TOKEN)


def _job(session: Session, job_id: str) -> TrainingJobRecord:
    session.expire_all()
    return session.get(TrainingJobRecord, job_id)


# ------------------------------------------------------------------ security


def test_internal_routes_require_the_shared_token(env, monkeypatch):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)

    missing = client.post(f"/internal/v1/training/jobs/{job_id}/claim", json={"task_id": "t", "worker_id": "w"})
    wrong = client.post(
        f"/internal/v1/training/jobs/{job_id}/claim",
        json={"task_id": "t", "worker_id": "w"},
        headers={"X-Internal-Token": "nope"},
    )
    monkeypatch.setattr(settings, "INTERNAL_API_TOKEN", None)
    disabled = _claim(client, job_id)

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert disabled.status_code == 503
    assert "/internal" not in str(client.get("/openapi.json").json()["paths"])


# ----------------------------------------------------------------- happy path


def test_worker_claims_reports_progress_and_finishes(env):
    client, session, dispatcher = env
    _add_upload(session, "up-1")
    job_id = _train(client)
    assert dispatcher.jobs == [job_id]
    assert _job(session, job_id).dispatched_at is not None

    claim = _claim(client, job_id)
    assert claim.status_code == 200
    document = claim.json()["documents"][0]
    assert document["storage_key"] == "tenants/user-owner/documents/up-1"
    doc_id = document["job_document_id"]

    assert _post(client, f"/{job_id}/documents/{doc_id}/processing", {"task_id": "task-1"}).json() == {"cancel_requested": False}
    completed = _post(client, f"/{job_id}/documents/{doc_id}/completed", {"task_id": "task-1", "chunks": [_chunk(0), _chunk(1)]})
    assert completed.status_code == 200
    finished = _post(client, f"/{job_id}/finish", {"task_id": "task-1", "outcome": "finished"})

    assert finished.json() == {"job_id": job_id, "status": "completed"}
    status = client.get(f"/api/v1/train/{job_id}?{OWNER}").json()
    assert status["status"] == "completed"
    assert status["completed_documents"] == 1
    assert status["attempts"] == 1
    assert len(session.scalars(select(TrainingChunkRecord)).all()) == 2


def test_chunks_for_another_owner_are_rejected(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)
    doc_id = _claim(client, job_id).json()["documents"][0]["job_document_id"]
    foreign = _chunk(0) | {"user_id": "someone-else"}

    response = _post(client, f"/{job_id}/documents/{doc_id}/completed", {"task_id": "task-1", "chunks": [foreign]})

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "chunk_owner_mismatch"


# ------------------------------------------------------ duplicates and retries


def test_duplicate_delivery_cannot_run_the_same_job_twice(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)

    assert _claim(client, job_id, "task-1").status_code == 200
    second = _claim(client, job_id, "task-2")

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "job_not_claimable"


def test_celery_retry_of_same_task_resumes_only_unfinished_documents(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    _add_upload(session, "up-2")
    job_id = _train(client)
    documents = _claim(client, job_id).json()["documents"]
    first = documents[0]["job_document_id"]
    _post(client, f"/{job_id}/documents/{first}/processing", {"task_id": "task-1"})
    _post(client, f"/{job_id}/documents/{first}/completed", {"task_id": "task-1", "chunks": [_chunk()]})

    retry = _claim(client, job_id, "task-1")

    assert retry.status_code == 200
    assert [d["job_document_id"] for d in retry.json()["documents"]] == [documents[1]["job_document_id"]]
    assert _job(session, job_id).attempts == 2


# --------------------------------------------------------------------- cancel


def test_cancel_queued_job_is_immediate_and_worker_cannot_claim_it(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)

    response = client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")

    assert response.status_code == 202
    assert response.json()["status"] == "cancelled"
    assert _claim(client, job_id).status_code == 409
    document = session.scalar(select(TrainingJobDocumentRecord).where(TrainingJobDocumentRecord.job_id == job_id))
    assert document.status == "cancelled"


def test_cancel_running_job_signals_worker_then_worker_finishes_cancelled(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    _add_upload(session, "up-2")
    job_id = _train(client)
    documents = _claim(client, job_id).json()["documents"]
    first = documents[0]["job_document_id"]
    _post(client, f"/{job_id}/documents/{first}/processing", {"task_id": "task-1"})
    _post(client, f"/{job_id}/documents/{first}/completed", {"task_id": "task-1", "chunks": [_chunk()]})

    cancel = client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")
    heartbeat = _post(client, f"/{job_id}/heartbeat", {"task_id": "task-1"})
    finished = _post(client, f"/{job_id}/finish", {"task_id": "task-1", "outcome": "cancelled"})

    assert cancel.json()["status"] == "cancelling"
    assert heartbeat.json() == {"cancel_requested": True}
    assert finished.json()["status"] == "cancelled"
    statuses = {d["upload_id"]: d["status"] for d in client.get(f"/api/v1/train/{job_id}?{OWNER}").json()["documents"]}
    assert statuses == {"up-1": "completed", "up-2": "cancelled"}


def test_cancel_finished_job_is_rejected(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)
    client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")

    again = client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")

    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "job_already_finished"


# -------------------------------------------------------------- retry/delete


def test_retry_creates_new_job_for_failed_documents_only(env):
    client, session, dispatcher = env
    _add_upload(session, "up-1")
    _add_upload(session, "up-2")
    job_id = _train(client)
    documents = {d["upload_id"]: d["job_document_id"] for d in _claim(client, job_id).json()["documents"]}
    _post(client, f"/{job_id}/documents/{documents['up-1']}/completed", {"task_id": "task-1", "chunks": [_chunk()]})
    _post(client, f"/{job_id}/documents/{documents['up-2']}/failed", {"task_id": "task-1", "failure_code": "document_parse_failed"})
    _post(client, f"/{job_id}/finish", {"task_id": "task-1", "outcome": "finished"})

    retry = client.post(f"/api/v1/train/{job_id}/retry?{OWNER}")

    assert retry.status_code == 202
    new_job_id = retry.json()["job_id"]
    assert new_job_id != job_id
    assert retry.json()["total_documents"] == 1
    assert dispatcher.jobs[-1] == new_job_id
    new_documents = client.get(f"/api/v1/train/{new_job_id}?{OWNER}").json()["documents"]
    assert [d["upload_id"] for d in new_documents] == ["up-2"]


def test_delete_only_finished_jobs(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)

    active = client.delete(f"/api/v1/train/{job_id}?{OWNER}")
    client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")
    deleted = client.delete(f"/api/v1/train/{job_id}?{OWNER}")

    assert active.status_code == 409
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/train/{job_id}?{OWNER}").status_code == 404


def test_list_is_owner_scoped_and_filterable(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    _add_upload(session, "up-other", user_id="other")
    job_id = _train(client)
    client.post("/api/v1/train", json={"userid": "other", "role": "admin"})

    mine = client.get(f"/api/v1/train?{OWNER}").json()
    queued = client.get(f"/api/v1/train?{OWNER}&status=queued").json()
    done = client.get(f"/api/v1/train?{OWNER}&status=completed").json()

    assert mine["total"] == 1 and mine["items"][0]["job_id"] == job_id
    assert queued["total"] == 1
    assert done["total"] == 0


# -------------------------------------------------------------------- sweeper


def test_broker_outage_keeps_job_queued_and_sweeper_resends_it(env):
    client, session, dispatcher = env
    _add_upload(session, "up-1")
    dispatcher.broker_down = True
    job_id = _train(client)
    assert _job(session, job_id).dispatched_at is None

    dispatcher.broker_down = False
    report = _post(client, "/sweep", {}).json()

    assert report["redispatched"] == [job_id]
    assert dispatcher.jobs == [job_id]
    assert _job(session, job_id).dispatched_at is not None


def test_dead_worker_job_is_requeued_and_old_worker_is_fenced_out(env):
    client, session, dispatcher = env
    _add_upload(session, "up-1")
    job_id = _train(client)
    doc_id = _claim(client, job_id, "task-1").json()["documents"][0]["job_document_id"]
    _post(client, f"/{job_id}/documents/{doc_id}/processing", {"task_id": "task-1"})
    job = _job(session, job_id)
    job.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
    session.commit()

    report = _post(client, "/sweep", {}).json()
    late_report = _post(client, f"/{job_id}/documents/{doc_id}/completed", {"task_id": "task-1", "chunks": [_chunk()]})

    assert report["requeued"] == [job_id]
    assert report["redispatched"] == [job_id]
    assert dispatcher.jobs[-1] == job_id
    assert late_report.status_code == 409
    assert _job(session, job_id).status == "queued"
    new_claim = _claim(client, job_id, "task-2")
    assert new_claim.status_code == 200
    assert [d["job_document_id"] for d in new_claim.json()["documents"]] == [doc_id]


def test_job_that_keeps_losing_workers_fails_after_max_attempts(env, monkeypatch):
    client, session, _ = env
    monkeypatch.setattr(settings, "TRAINING_MAX_ATTEMPTS", 1)
    _add_upload(session, "up-1")
    job_id = _train(client)
    _claim(client, job_id)
    job = _job(session, job_id)
    job.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
    session.commit()

    report = _post(client, "/sweep", {}).json()

    assert report["failed"] == [job_id]
    job = _job(session, job_id)
    assert job.status == "failed" and job.error_code == "worker_lost"
    chatbot_document = session.scalar(select(ChatbotDocumentRecord))
    assert chatbot_document.status == "failed"


def test_stuck_cancel_is_finalized_by_sweeper(env):
    client, session, _ = env
    _add_upload(session, "up-1")
    job_id = _train(client)
    _claim(client, job_id)
    client.post(f"/api/v1/train/{job_id}/cancel?{OWNER}")
    job = _job(session, job_id)
    job.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
    session.commit()

    report = _post(client, "/sweep", {}).json()

    assert report["cancelled"] == [job_id]
    assert _job(session, job_id).status == "cancelled"
