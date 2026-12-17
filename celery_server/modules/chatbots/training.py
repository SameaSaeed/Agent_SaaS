"""Worker-side orchestration for document parsing, chunking, and indexing.

Runs on the Celery server. It has no database: the job is claimed from the API
server, each document's outcome is reported back, and the API persists it.

Failure handling:
* one bad document          -> reported ``failed``; the job continues with the next document
* cancel requested          -> stop at the next safe point, remove partial vectors, finish ``cancelled``
* soft time limit           -> remove partial vectors, finish ``failed`` (``job_timeout``)
* API server unreachable    -> raised to Celery, which retries the task; the retry resumes
                               from the documents that are not completed yet
* job taken by another task -> stop quietly without touching vectors
"""

import asyncio
import contextlib
import logging
from typing import Any

from celery.exceptions import SoftTimeLimitExceeded

from infrastructure.messaging.api_client import (
    ClaimedDocument,
    ClaimedJob,
    JobNotOwnedError,
    TrainingApiClient,
    TrainingApiUnavailableError,
)
from infrastructure.storage.base import ObjectStorage
from modules.chunking.base import ChunkingConfig
from modules.chunking.legacy_pipeline import ChunkingPipeline
from modules.document_processing.archive import ArchiveExtractionError, SafeZipExtractor
from modules.document_processing.parsers import DocumentParseError, DocumentParserRegistry
from modules.document_processing.pipeline import DocumentProcessingPipeline
from modules.embeddings.agentic import OllamaAgenticBoundarySelector
from modules.embeddings.base import EmbeddingStrategy
from modules.embeddings.registry import EmbeddingProviderRegistry
from modules.vector_store.adapters import QdrantVectorStore
from shared.config.config import Settings, settings
from shared.contracts.tasks import OUTCOME_CANCELLED, OUTCOME_FAILED, OUTCOME_FINISHED
from shared.exceptions.exceptions import ProviderError
from shared.schemas.models import TenantContext
from shared.utils.retry import retry_async

logger = logging.getLogger(__name__)


class JobCancelled(Exception):
    """The owner cancelled the job; stop at a safe point."""


class TrainingSourceError(ValueError):
    """The source document cannot be used (for example it was deleted)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# Errors that end the whole job instead of failing one document.
_JOB_LEVEL_ERRORS = (JobCancelled, JobNotOwnedError, TrainingApiUnavailableError, SoftTimeLimitExceeded)


class _JobSignals:
    """Cancel/lost flags shared by the document loop and the heartbeat.

    The heartbeat interrupts the document that is being processed, so a cancel
    takes effect within one heartbeat interval even for a single huge document.
    Interrupting is safe: the worker never writes to the database, and the
    interrupted document's partial vectors are removed before reporting.
    """

    def __init__(self) -> None:
        self.cancel_requested = False
        self.lost = False
        self.current_document: asyncio.Task | None = None

    def update(self, cancel_requested: bool) -> None:
        if cancel_requested:
            self.cancel_requested = True
            self.interrupt()

    def mark_lost(self) -> None:
        self.lost = True
        self.interrupt()

    def interrupt(self) -> None:
        if self.current_document is not None and not self.current_document.done():
            self.current_document.cancel()

    def raise_if_stopped(self) -> None:
        if self.lost:
            raise JobNotOwnedError("Training job is owned by another task")
        if self.cancel_requested:
            raise JobCancelled()


class TrainingService:
    """Run one claimed training job on this worker."""

    def __init__(
        self,
        object_storage: ObjectStorage,
        *,
        config: Settings = settings,
        parser_registry: DocumentParserRegistry | None = None,
        embedding_provider: EmbeddingStrategy | None = None,
        vector_store: QdrantVectorStore | None = None,
        archive_extractor: SafeZipExtractor | None = None,
        agentic_selector: Any | None = None,
    ) -> None:
        self._storage = object_storage
        self._config = config
        self._parsers = parser_registry or DocumentParserRegistry()
        self._embeddings = embedding_provider or EmbeddingProviderRegistry().default(
            config=config,
            provider_name=config.EMBEDDING_PROVIDER,
            model=config.VLLM_EMBEDDING_MODEL,
            base_url=config.VLLM_API_URL,
            timeout=config.VLLM_API_TIMEOUT_SECONDS,
            dimensions=config.QDRANT_VECTOR_SIZE,
        )
        self._vectors = vector_store or QdrantVectorStore(config)
        self._agentic_selector = agentic_selector or OllamaAgenticBoundarySelector(config)
        self._archives = archive_extractor or SafeZipExtractor(config)
        self._chunk_pipeline = ChunkingPipeline(
            embeddings=self._embeddings,
            agentic_selector=self._agentic_selector,
        )
        self._document_pipeline = DocumentProcessingPipeline(
            parser_registry=self._parsers,
            chunking_pipeline=self._chunk_pipeline,
            embedding_provider=self._embeddings,
            vector_store=self._vectors,
        )

    async def run_job(self, job_id: str, api: TrainingApiClient, *, worker_id: str) -> str:
        """Claim and process a job. Returns the outcome; raises only for Celery retries."""
        job = await api.claim(job_id, worker_id=worker_id)
        if job is None:
            logger.info("Training job not claimable; skipping", extra={"job_id": job_id})
            return "skipped"

        signals = _JobSignals()
        heartbeat = asyncio.create_task(self._heartbeat_loop(api, job_id, signals))
        try:
            try:
                await self._process_job(api, job, signals)
            except JobCancelled:
                await api.finish(job_id, OUTCOME_CANCELLED)
                logger.info("Training job cancelled", extra={"job_id": job_id})
                return OUTCOME_CANCELLED
            except SoftTimeLimitExceeded:
                logger.error("Training job hit its time limit", extra={"job_id": job_id})
                await api.finish(job_id, OUTCOME_FAILED, "job_timeout")
                return OUTCOME_FAILED
            except (JobNotOwnedError, TrainingApiUnavailableError):
                raise
            except Exception as exc:
                failure_code = self._failure_code(exc)
                logger.exception("Background training job failed", extra={"job_id": job_id, "failure_code": failure_code})
                await api.finish(job_id, OUTCOME_FAILED, failure_code)
                return OUTCOME_FAILED
            status = await api.finish(job_id, OUTCOME_FINISHED)
            logger.info("Training job completed", extra={"job_id": job_id, "status": status})
            return OUTCOME_FINISHED
        except JobNotOwnedError:
            logger.warning("Training job was taken over or closed elsewhere; stopping", extra={"job_id": job_id})
            return "lost"
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await heartbeat

    async def _heartbeat_loop(self, api: TrainingApiClient, job_id: str, signals: _JobSignals) -> None:
        """Tell the API we are alive and pick up cancel requests while a document runs."""
        while True:
            await asyncio.sleep(self._config.TRAINING_HEARTBEAT_INTERVAL_SECONDS)
            try:
                signals.update(await api.heartbeat(job_id))
            except JobNotOwnedError:
                signals.mark_lost()
                return
            except Exception:
                logger.warning("Training heartbeat failed", extra={"job_id": job_id}, exc_info=True)

    async def _process_job(self, api: TrainingApiClient, job: ClaimedJob, signals: _JobSignals) -> None:
        context = TenantContext(tenant_id=job.tenant_id, user_id=job.user_id)
        chunking = ChunkingConfig(**job.strategy_config)
        total_documents = job.total_documents
        logger.info(
            f"Training job started: job={job.job_id} documents={total_documents} pending={len(job.documents)}",
            extra={
                "job_id": job.job_id,
                "chatbot_id": job.chatbot_id,
                "user_id": job.user_id,
                "tenant_id": job.tenant_id,
                "total_documents": total_documents,
            },
        )
        for document_number, document in enumerate(job.documents, start=1):
            signals.raise_if_stopped()
            signals.update(await api.document_processing(job.job_id, document.job_document_id))
            signals.raise_if_stopped()
            document_name = document.filename or document.source_url or document.upload_id
            try:
                chunk_rows = await self._run_interruptible(
                    signals,
                    self._process_document(job, document, context, chunking, signals, document_number, len(job.documents)),
                )
                signals.update(await api.document_completed(job.job_id, document.job_document_id, chunk_rows))
                logger.info(
                    f"Training document completed: [{document_number}/{len(job.documents)}] {document_name} chunks={len(chunk_rows)}",
                    extra={
                        "job_id": job.job_id,
                        "chatbot_id": job.chatbot_id,
                        "upload_id": document.upload_id,
                        "source_filename": document_name,
                        "chunk_count": len(chunk_rows),
                    },
                )
            except _JOB_LEVEL_ERRORS as exc:
                if not isinstance(exc, JobNotOwnedError):
                    # Another task may now own this upload; only clean up while we still own it.
                    await self._cleanup_vectors(context, job, document)
                raise
            except Exception as exc:
                failure_code = self._failure_code(exc)
                logger.exception(
                    f"Training document failed: [{document_number}/{len(job.documents)}] {document_name} error={failure_code}",
                    extra={
                        "job_id": job.job_id,
                        "upload_id": document.upload_id,
                        "chatbot_id": job.chatbot_id,
                        "source_filename": document_name,
                        "failure_code": failure_code,
                    },
                )
                await self._cleanup_vectors(context, job, document)
                signals.update(await api.document_failed(job.job_id, document.job_document_id, failure_code))

    @staticmethod
    async def _run_interruptible(signals: _JobSignals, work) -> list[dict[str, object]]:
        """Run one document as a task the heartbeat can interrupt on cancel/takeover."""
        task = asyncio.ensure_future(work)
        signals.current_document = task
        try:
            return await task
        except asyncio.CancelledError:
            if signals.lost or signals.cancel_requested:
                signals.raise_if_stopped()
            raise  # the whole job is being cancelled (e.g. shutdown), not a user request
        finally:
            signals.current_document = None

    async def _process_document(
        self,
        job: ClaimedJob,
        document: ClaimedDocument,
        context: TenantContext,
        chunking: ChunkingConfig,
        signals: _JobSignals,
        document_number: int,
        total_documents: int,
    ) -> list[dict[str, object]]:
        document_name = document.filename or document.source_url or document.upload_id
        logger.info(
            f"Training document started: [{document_number}/{total_documents}] {document_name}",
            extra={
                "job_id": job.job_id,
                "chatbot_id": job.chatbot_id,
                "upload_id": document.upload_id,
                "source_filename": document_name,
            },
        )
        if not document.storage_key:
            raise TrainingSourceError("upload_unavailable", "Source upload is unavailable")
        # Re-training replaces the document: drop its old vectors first (also clears a crashed attempt).
        await self._vectors.delete_upload(context, job.chatbot_id, document.upload_id)
        storage_key = document.storage_key
        original = await retry_async(
            lambda: self._storage.download(storage_key),
            operation_name="source_document_download",
            logger=logger,
        )
        members = self._source_members(document, original)
        chunk_rows: list[dict[str, object]] = []
        for member_number, (source_name, filename, content) in enumerate(members, start=1):
            signals.raise_if_stopped()
            logger.info(
                f"Training file processing: [{document_number}/{total_documents}] member={member_number}/{len(members)} filename={filename}",
                extra={
                    "job_id": job.job_id,
                    "upload_id": document.upload_id,
                    "source_filename": filename,
                    "source_name": source_name,
                },
            )
            rows = await self._document_pipeline.process(
                filename=filename,
                content=content,
                context=context,
                chatbot_id=job.chatbot_id,
                upload_id=document.upload_id,
                chunking=chunking,
                source_name=source_name,
            )
            if rows:
                chunk_rows.extend(rows)
        if not chunk_rows:
            raise DocumentParseError("No chunks were generated from the source")
        return chunk_rows

    async def _cleanup_vectors(self, context: TenantContext, job: ClaimedJob, document: ClaimedDocument) -> None:
        try:
            await self._vectors.delete_upload(context, job.chatbot_id, document.upload_id)
        except Exception as cleanup_error:
            logger.warning(
                "Could not clean up partial vectors for training document",
                extra={"job_id": job.job_id, "upload_id": document.upload_id},
                exc_info=cleanup_error,
            )

    def _source_members(self, document: ClaimedDocument, content: bytes) -> tuple[tuple[str, str, bytes], ...]:
        if document.source_type != "zip" and not document.filename.lower().endswith(".zip"):
            return (("", document.filename, content),)
        members = self._archives.extract(document.filename, content)
        return tuple((member.name, member.name, member.content) for member in members)

    @staticmethod
    def _failure_code(error: Exception) -> str:
        if isinstance(error, TrainingSourceError):
            return error.code
        if isinstance(error, ArchiveExtractionError):
            return error.code
        if isinstance(error, DocumentParseError):
            return "document_parse_failed"
        cause: BaseException | None = error
        while cause is not None:
            if isinstance(cause, TimeoutError) or "timeout" in type(cause).__name__.casefold():
                return "provider_timeout"
            cause = cause.__cause__
        if isinstance(error, ProviderError):
            specific = getattr(error, "failure_code", None)
            return specific if isinstance(specific, str) else "ai_or_vector_provider_unavailable"
        code = getattr(error, "code", None)
        if isinstance(code, str) and code:
            return code[:64]
        if isinstance(error, (ValueError, KeyError, TypeError)):
            return "invalid_training_data"
        return "training_document_failed"
