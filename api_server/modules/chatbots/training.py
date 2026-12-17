"""API-side training orchestration: queue jobs, owner commands, and worker callbacks.

The heavy pipeline (download, parse, chunk, embed, index) runs on the Celery
server. This module owns every database write for training, because the SQLite
database lives only on the API server:

* ``TrainingService``           -> what users can do (create, list, cancel, retry, delete)
* ``TrainingWorkerCoordinator`` -> what the Celery server reports (claim, progress, finish)
                                    and the sweeper that recovers stuck jobs
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from infrastructure.database.training_models import ChatbotRecord, TrainingJobRecord
from infrastructure.database.training_repository import TrainingRepository, TrainingRepositoryError
from modules.chunking.base import ChunkingConfig
from shared.config.config import Settings, settings
from shared.contracts.tasks import OUTCOME_CANCELLED, OUTCOME_FAILED, OUTCOME_FINISHED
from shared.schemas.models import TenantContext

logger = logging.getLogger(__name__)


class JobDispatcher(Protocol):
    """Port for handing a job to the background workers (Celery in production)."""

    def dispatch_training_job(self, job_id: str) -> str:
        """Send the job and return the broker task id; raise if the broker is unreachable."""
        ...


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- users


class TrainingService:
    """Queue and manage incremental training jobs for owned chatbots."""

    def __init__(self, dispatcher: JobDispatcher, *, config: Settings = settings) -> None:
        self._dispatcher = dispatcher
        self._config = config

    def queue_job(
        self,
        context: TenantContext,
        session: Any,
        *,
        role: str,
        chunking: ChunkingConfig,
        chatbot_id: str | None = None,
    ) -> TrainingJobRecord:
        """Persist chatbot ownership, job, and incremental upload assignments.

        Omitting ``chatbot_id`` reuses the user's existing chatbot or creates a random one.
        """
        repository = TrainingRepository(session)
        job, _ = repository.create_job(
            context,
            role=role,
            chatbot_id=chatbot_id,
            strategy_config={
                "strategy": chunking.strategy,
                "chunk_size": chunking.chunk_size,
                "overlap": chunking.overlap,
                "min_chunk_size": chunking.min_chunk_size,
                "max_chunk_size": chunking.max_chunk_size,
                "breakpoint_percentile": chunking.breakpoint_percentile,
            },
        )
        return job

    def dispatch_job(self, session: Any, job_id: str) -> bool:
        """Send a committed job to the workers.

        If Redis is unreachable the job simply stays ``queued`` with no
        ``dispatched_at``; the sweeper sends it again, so the job is never lost.
        """
        try:
            task_id = self._dispatcher.dispatch_training_job(job_id)
        except Exception:
            logger.exception("Could not send training job to the broker; sweeper will retry", extra={"job_id": job_id})
            return False
        TrainingRepository(session).mark_job_dispatched(job_id, task_id)
        return True

    def get_owned_job(self, session: Any, context: TenantContext, job_id: str):
        """Return a job and documents only when owned by the requesting identity."""
        return TrainingRepository(session).get_owned_job(context, job_id)

    def list_jobs(
        self,
        session: Any,
        context: TenantContext,
        *,
        chatbot_id: str | None,
        status: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[TrainingJobRecord], int]:
        return TrainingRepository(session).list_jobs(
            context, chatbot_id=chatbot_id, status=status, limit=limit, offset=offset
        )

    def cancel_job(self, session: Any, context: TenantContext, job_id: str) -> TrainingJobRecord:
        """Cancel immediately if queued; otherwise ask the worker to stop at its next safe point."""
        job = TrainingRepository(session).request_cancel(context, job_id)
        logger.info("Training job cancel requested", extra={"job_id": job_id, "status": job.status})
        return job

    def retry_job(self, session: Any, context: TenantContext, job_id: str) -> TrainingJobRecord:
        """Create a new job for the failed and cancelled documents of a finished job."""
        repository = TrainingRepository(session)
        previous, upload_ids = repository.retryable_upload_ids(context, job_id)
        job, _ = repository.create_job(
            context,
            role=self._chatbot_role(session, previous.chatbot_id),
            chatbot_id=previous.chatbot_id,
            strategy_config=dict(previous.strategy_config),
            upload_ids=upload_ids,
        )
        logger.info("Training job retried", extra={"job_id": job.id, "retry_of": job_id})
        return job

    def delete_job(self, session: Any, context: TenantContext, job_id: str) -> None:
        TrainingRepository(session).delete_job(context, job_id)

    @staticmethod
    def _chatbot_role(session: Any, chatbot_id: str) -> str:
        chatbot = session.get(ChatbotRecord, chatbot_id)
        return chatbot.role if chatbot is not None else "provider"


# ------------------------------------------------------------------------ workers


@dataclass(frozen=True)
class WorkerDocument:
    """What a worker needs to process one document (no database access on the worker)."""

    job_document_id: str
    upload_id: str
    filename: str
    source_type: str
    storage_key: str | None
    source_url: str | None


@dataclass(frozen=True)
class WorkerJob:
    """Claimed job handed to the Celery server."""

    job_id: str
    tenant_id: str
    user_id: str
    chatbot_id: str
    strategy_config: dict[str, Any]
    total_documents: int
    documents: list[WorkerDocument]


@dataclass
class SweepReport:
    redispatched: list[str] = field(default_factory=list)
    requeued: list[str] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class TrainingWorkerCoordinator:
    """Apply Celery-server reports to the database, guarded by task ownership."""

    def __init__(self, *, config: Settings = settings) -> None:
        self._config = config

    def _stale_before(self) -> datetime:
        return _utcnow() - timedelta(seconds=self._config.TRAINING_HEARTBEAT_STALE_SECONDS)

    def claim_job(self, session: Any, job_id: str, *, task_id: str, worker_id: str) -> WorkerJob | None:
        """Give the job to this task, or return None if it must not run it."""
        repository = TrainingRepository(session)
        job = repository.claim_job(job_id, task_id=task_id, worker_id=worker_id, stale_before=self._stale_before())
        if job is None:
            return None
        documents = [
            WorkerDocument(
                job_document_id=job_document.id,
                upload_id=upload.id,
                filename=upload.filename,
                source_type=upload.source_type,
                storage_key=upload.storage_key,
                source_url=upload.source_url,
            )
            for job_document, upload in repository.pending_worker_documents(job_id)
        ]
        logger.info(
            "Training job claimed",
            extra={"job_id": job_id, "task_id": task_id, "worker_id": worker_id, "attempt": job.attempts, "pending_documents": len(documents)},
        )
        return WorkerJob(
            job_id=job.id,
            tenant_id=job.tenant_id,
            user_id=job.user_id,
            chatbot_id=job.chatbot_id,
            strategy_config=dict(job.strategy_config),
            total_documents=job.total_documents,
            documents=documents,
        )

    def heartbeat(self, session: Any, job_id: str, *, task_id: str) -> bool:
        """Record that the worker is alive; return whether a cancel was requested."""
        repository = TrainingRepository(session)
        job = repository.get_worker_job(job_id, task_id)
        repository.touch_heartbeat(job)
        return job.status == "cancelling"

    def document_processing(self, session: Any, job_id: str, job_document_id: str, *, task_id: str) -> bool:
        repository = TrainingRepository(session)
        job = repository.get_worker_job(job_id, task_id)
        job_document = repository.get_job_document(job_id, job_document_id)
        repository.mark_document_processing(job_document.id, job.chatbot_id, job_document.upload_id)
        repository.clear_existing_chunks(job.chatbot_id, job_document.upload_id)
        repository.touch_heartbeat(job)
        return job.status == "cancelling"

    def document_completed(
        self,
        session: Any,
        job_id: str,
        job_document_id: str,
        *,
        task_id: str,
        chunks: list[dict[str, object]],
    ) -> bool:
        repository = TrainingRepository(session)
        job = repository.get_worker_job(job_id, task_id)
        job_document = repository.get_job_document(job_id, job_document_id)
        self._ensure_owned_chunks(job, chunks)
        repository.mark_document_completed(
            job_document_id=job_document.id,
            chatbot_id=job.chatbot_id,
            upload_id=job_document.upload_id,
            chunks=chunks,
        )
        repository.touch_heartbeat(job)
        return job.status == "cancelling"

    def document_failed(self, session: Any, job_id: str, job_document_id: str, *, task_id: str, failure_code: str) -> bool:
        repository = TrainingRepository(session)
        job = repository.get_worker_job(job_id, task_id)
        job_document = repository.get_job_document(job_id, job_document_id)
        repository.mark_document_failed(job_document.id, job.chatbot_id, job_document.upload_id, failure_code)
        repository.touch_heartbeat(job)
        return job.status == "cancelling"

    def finish(self, session: Any, job_id: str, *, task_id: str, outcome: str, error_code: str | None) -> TrainingJobRecord:
        """Close the job with the worker's final outcome."""
        repository = TrainingRepository(session)
        job = repository.get_worker_job(job_id, task_id)
        if outcome == OUTCOME_FINISHED:
            repository.finish_job(job_id)
        elif outcome == OUTCOME_CANCELLED:
            repository.finalize_cancelled(job_id)
        elif outcome == OUTCOME_FAILED:
            repository.mark_job_failed(job_id, error_code or "training_job_failed")
        else:
            raise TrainingRepositoryError("invalid_outcome", "Unknown job outcome", 422)
        session.refresh(job)
        logger.info("Training job finished", extra={"job_id": job_id, "status": job.status, "outcome": outcome})
        return job

    def sweep(self, session: Any, dispatcher: JobDispatcher) -> SweepReport:
        """Recover jobs lost to broker outages or dead workers. Safe to run any time."""
        repository = TrainingRepository(session)
        report = SweepReport()
        for job in repository.find_stale_jobs(self._stale_before()):
            if job.status == "cancelling":
                repository.finalize_cancelled(job.id)
                report.cancelled.append(job.id)
            elif job.attempts >= self._config.TRAINING_MAX_ATTEMPTS:
                repository.mark_job_failed(job.id, "worker_lost")
                report.failed.append(job.id)
            else:
                repository.requeue_job(job.id)
                report.requeued.append(job.id)
        redispatch_before = _utcnow() - timedelta(seconds=self._config.TRAINING_REDISPATCH_AFTER_SECONDS)
        for job in repository.find_undispatched_jobs(redispatch_before):
            try:
                task_id = dispatcher.dispatch_training_job(job.id)
            except Exception:
                logger.exception("Sweeper could not send training job", extra={"job_id": job.id})
                break  # broker is down; try again on the next sweep
            repository.mark_job_dispatched(job.id, task_id)
            report.redispatched.append(job.id)
        if report.redispatched or report.requeued or report.cancelled or report.failed:
            logger.warning(
                "Training sweeper recovered jobs",
                extra={
                    "redispatched": len(report.redispatched),
                    "requeued": len(report.requeued),
                    "cancelled": len(report.cancelled),
                    "failed": len(report.failed),
                },
            )
        return report

    @staticmethod
    def _ensure_owned_chunks(job: TrainingJobRecord, chunks: list[dict[str, object]]) -> None:
        """Never let a worker write chunks under another tenant or user."""
        for chunk in chunks:
            if str(chunk.get("tenant_id")) != job.tenant_id or str(chunk.get("user_id")) != job.user_id:
                raise TrainingRepositoryError("chunk_owner_mismatch", "Chunk owner does not match the job", 422)

