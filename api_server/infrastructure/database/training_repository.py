"""Tenant-scoped persistence operations for incremental chatbot training."""

from collections.abc import Collection
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.orm import Session

from shared.schemas.models import TenantContext
from infrastructure.database.training_models import (
    ChatbotDocumentRecord,
    ChatbotRecord,
    TrainingChunkRecord,
    TrainingJobDocumentRecord,
    TrainingJobRecord,
)
from infrastructure.database.upload_models import UploadRecord

# Job is waiting in Redis or being worked on.
ACTIVE_JOB_STATUSES = frozenset({"queued", "processing", "cancelling"})
# A worker owns the job and may report progress.
WORKING_JOB_STATUSES = frozenset({"processing", "cancelling"})
# Nothing will change the job anymore.
TERMINAL_JOB_STATUSES = frozenset({"completed", "completed_with_errors", "failed", "cancelled"})
# Document results that are final inside one job.
TERMINAL_DOCUMENT_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TrainingRepositoryError(ValueError):
    """Safe training persistence/ownership error."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class TrainingRepository:
    """Read and update training records under one verified tenant/user."""

    def __init__(self, session: Session) -> None:
        self._session = session

    # ------------------------------------------------------------------ chatbots

    def get_owned_chatbot(self, context: TenantContext) -> ChatbotRecord | None:
        """Return the user's existing chatbot, if any (oldest first)."""
        return self._session.scalar(
            select(ChatbotRecord)
            .where(
                ChatbotRecord.tenant_id == context.tenant_id,
                ChatbotRecord.user_id == context.user_id,
            )
            .order_by(ChatbotRecord.created_at, ChatbotRecord.chatbot_id)
            .limit(1)
        )

    def resolve_or_create_chatbot(
        self,
        context: TenantContext,
        *,
        role: str,
        chatbot_id: str | None = None,
    ) -> ChatbotRecord:
        """Reuse the user's chatbot, or create one with a random id on first train.

        If ``chatbot_id`` is provided, use that owned chatbot (create if missing).
        Otherwise look up by userid; generate a new UUID when none exists.
        """
        if chatbot_id:
            chatbot = self._session.get(ChatbotRecord, chatbot_id)
            if chatbot is not None and (chatbot.tenant_id != context.tenant_id or chatbot.user_id != context.user_id):
                raise TrainingRepositoryError("chatbot_forbidden", "Chatbot is not owned by this user", 404)
            if chatbot is None:
                chatbot = ChatbotRecord(
                    chatbot_id=chatbot_id,
                    tenant_id=context.tenant_id,
                    user_id=context.user_id,
                    role=role,
                    status="new",
                )
                self._session.add(chatbot)
            return chatbot

        existing = self.get_owned_chatbot(context)
        if existing is not None:
            return existing

        chatbot = ChatbotRecord(
            chatbot_id=str(uuid4()),
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            role=role,
            status="new",
        )
        self._session.add(chatbot)
        return chatbot

    # ------------------------------------------------------------- job creation

    def create_job(
        self,
        context: TenantContext,
        *,
        role: str,
        strategy_config: dict[str, object],
        chatbot_id: str | None = None,
        upload_ids: Collection[str] | None = None,
    ) -> tuple[TrainingJobRecord, tuple[str, ...]]:
        """Create/find the owned chatbot and queue only new eligible uploads.

        ``upload_ids`` limits the job to those uploads (used by retry).
        """
        chatbot = self.resolve_or_create_chatbot(context, role=role, chatbot_id=chatbot_id)
        resolved_chatbot_id = chatbot.chatbot_id

        query = select(UploadRecord).where(
            UploadRecord.tenant_id == context.tenant_id,
            UploadRecord.user_id == context.user_id,
            UploadRecord.status == "completed",
            UploadRecord.deleted_at.is_(None),
            UploadRecord.storage_key.is_not(None),
        )
        if upload_ids is not None:
            query = query.where(UploadRecord.id.in_(list(upload_ids)))
        uploads = self._session.scalars(query.order_by(UploadRecord.created_at, UploadRecord.id)).all()
        selected: list[UploadRecord] = []
        for upload in uploads:
            trained = self._session.scalar(
                select(ChatbotDocumentRecord).where(
                    ChatbotDocumentRecord.chatbot_id == resolved_chatbot_id,
                    ChatbotDocumentRecord.upload_id == upload.id,
                )
            )
            if trained is None or trained.status not in {"queued", "processing", "completed"}:
                selected.append(upload)
        if not selected:
            self._session.rollback()
            raise TrainingRepositoryError("no_new_documents", "No new completed documents are available", 409)

        job = TrainingJobRecord(
            id=str(uuid4()),
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            chatbot_id=resolved_chatbot_id,
            status="queued",
            strategy_config=strategy_config,
            total_documents=len(selected),
        )
        self._session.add(job)
        job_document_ids: list[str] = []
        now = _utcnow()
        for upload in selected:
            chatbot_document = self._session.scalar(
                select(ChatbotDocumentRecord).where(
                    ChatbotDocumentRecord.chatbot_id == resolved_chatbot_id,
                    ChatbotDocumentRecord.upload_id == upload.id,
                )
            )
            if chatbot_document is None:
                chatbot_document = ChatbotDocumentRecord(
                    id=str(uuid4()),
                    tenant_id=context.tenant_id,
                    user_id=context.user_id,
                    chatbot_id=resolved_chatbot_id,
                    upload_id=upload.id,
                    status="queued",
                )
                self._session.add(chatbot_document)
            else:
                chatbot_document.status = "queued"
                chatbot_document.failure_code = None
                chatbot_document.updated_at = now
            job_document = TrainingJobDocumentRecord(
                id=str(uuid4()),
                job_id=job.id,
                upload_id=upload.id,
                status="queued",
            )
            self._session.add(job_document)
            job_document_ids.append(job_document.id)
        try:
            self._session.commit()
            self._session.refresh(job)
        except Exception:
            self._session.rollback()
            raise
        return job, tuple(job_document_ids)

    def mark_job_dispatched(self, job_id: str, task_id: str) -> None:
        """Record that the job's task message reached Redis."""
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None or job.status != "queued":
            return
        job.celery_task_id = task_id
        job.dispatched_at = _utcnow()
        self._commit()

    # -------------------------------------------------------------- owner reads

    def get_job(self, context: TenantContext, job_id: str) -> TrainingJobRecord | None:
        """Get a job only for its owner."""
        return self._session.scalar(
            select(TrainingJobRecord).where(
                TrainingJobRecord.id == job_id,
                TrainingJobRecord.tenant_id == context.tenant_id,
                TrainingJobRecord.user_id == context.user_id,
            )
        )

    def get_owned_job(self, context: TenantContext, job_id: str) -> tuple[TrainingJobRecord, list[TrainingJobDocumentRecord]] | None:
        """Return a job and its item results only to the requesting owner."""
        job = self.get_job(context, job_id)
        if job is None:
            return None
        return job, self._job_document_rows(job_id)

    def list_jobs(
        self,
        context: TenantContext,
        *,
        chatbot_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[TrainingJobRecord], int]:
        """Return the owner's jobs, newest first, plus the total matching count."""
        filters = [
            TrainingJobRecord.tenant_id == context.tenant_id,
            TrainingJobRecord.user_id == context.user_id,
        ]
        if chatbot_id:
            filters.append(TrainingJobRecord.chatbot_id == chatbot_id)
        if status:
            filters.append(TrainingJobRecord.status == status)
        total = self._session.scalar(select(func.count()).select_from(TrainingJobRecord).where(*filters)) or 0
        jobs = self._session.scalars(
            select(TrainingJobRecord)
            .where(*filters)
            .order_by(TrainingJobRecord.created_at.desc(), TrainingJobRecord.id)
            .limit(limit)
            .offset(offset)
        ).all()
        return list(jobs), int(total)

    def get_job_documents(self, job_id: str) -> list[tuple[TrainingJobDocumentRecord, UploadRecord]]:
        """Return job uploads that are still present and not deleted."""
        rows = self._session.execute(
            select(TrainingJobDocumentRecord, UploadRecord)
            .join(UploadRecord, UploadRecord.id == TrainingJobDocumentRecord.upload_id)
            .where(TrainingJobDocumentRecord.job_id == job_id, UploadRecord.deleted_at.is_(None))
            .order_by(UploadRecord.created_at, UploadRecord.id)
        ).all()
        return [(job_document, upload) for job_document, upload in rows]

    # ---------------------------------------------------------- owner commands

    def request_cancel(self, context: TenantContext, job_id: str) -> TrainingJobRecord:
        """Cancel a queued job now, or ask the worker to stop a running one."""
        job = self.get_job(context, job_id)
        if job is None:
            raise TrainingRepositoryError("training_job_not_found", "Training job was not found", 404)
        if job.status in TERMINAL_JOB_STATUSES:
            raise TrainingRepositoryError("job_already_finished", "Training job has already finished", 409)
        now = _utcnow()
        if job.status == "queued":
            # Atomic: only wins if no worker claimed the job in the meantime.
            result = self._session.execute(
                update(TrainingJobRecord)
                .where(TrainingJobRecord.id == job_id, TrainingJobRecord.status == "queued")
                .values(status="cancelling", cancel_requested_at=now)
            )
            self._session.commit()
            if result.rowcount == 1:
                self.finalize_cancelled(job_id)
                self._session.refresh(job)
                return job
            self._session.refresh(job)
        if job.status == "processing":
            job.status = "cancelling"
            job.cancel_requested_at = now
            self._commit()
        return job

    def delete_job(self, context: TenantContext, job_id: str) -> None:
        """Delete a finished job's history; trained chunks and vectors are untouched."""
        job = self.get_job(context, job_id)
        if job is None:
            raise TrainingRepositoryError("training_job_not_found", "Training job was not found", 404)
        if job.status not in TERMINAL_JOB_STATUSES:
            raise TrainingRepositoryError("job_still_active", "Cancel the job before deleting it", 409)
        self._session.execute(delete(TrainingJobDocumentRecord).where(TrainingJobDocumentRecord.job_id == job_id))
        self._session.delete(job)
        self._commit()

    def retryable_upload_ids(self, context: TenantContext, job_id: str) -> tuple[TrainingJobRecord, list[str]]:
        """Return a finished job and its failed or cancelled uploads."""
        job = self.get_job(context, job_id)
        if job is None:
            raise TrainingRepositoryError("training_job_not_found", "Training job was not found", 404)
        if job.status not in TERMINAL_JOB_STATUSES:
            raise TrainingRepositoryError("job_still_active", "Training job is still running", 409)
        upload_ids = [
            document.upload_id
            for document in self._job_document_rows(job_id)
            if document.status in {"failed", "cancelled"}
        ]
        if not upload_ids:
            raise TrainingRepositoryError("nothing_to_retry", "Training job has no failed or cancelled documents", 409)
        return job, upload_ids

    # ------------------------------------------------------- worker callbacks

    def claim_job(self, job_id: str, *, task_id: str, worker_id: str, stale_before: datetime) -> TrainingJobRecord | None:
        """Atomically give the job to one Celery task.

        Wins when the job is queued, or when it is processing and either this same
        task is retrying it or the previous worker stopped sending heartbeats.
        Returns None when another worker owns the job or it is no longer runnable.
        """
        now = _utcnow()
        result = self._session.execute(
            update(TrainingJobRecord)
            .where(
                TrainingJobRecord.id == job_id,
                or_(
                    TrainingJobRecord.status == "queued",
                    and_(
                        TrainingJobRecord.status == "processing",
                        or_(
                            TrainingJobRecord.celery_task_id == task_id,
                            TrainingJobRecord.heartbeat_at.is_(None),
                            TrainingJobRecord.heartbeat_at < stale_before,
                        ),
                    ),
                ),
            )
            .values(
                status="processing",
                started_at=func.coalesce(TrainingJobRecord.started_at, now),
                heartbeat_at=now,
                celery_task_id=task_id,
                worker_id=worker_id,
                attempts=TrainingJobRecord.attempts + 1,
            )
        )
        self._session.commit()
        if result.rowcount != 1:
            return None
        job = self._session.get(TrainingJobRecord, job_id)
        if job is not None:
            self._session.refresh(job)
        return job

    def get_worker_job(self, job_id: str, task_id: str) -> TrainingJobRecord:
        """Return the job only if ``task_id`` still owns it (fencing for old workers)."""
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None:
            raise TrainingRepositoryError("training_job_not_found", "Training job was not found", 404)
        if job.status not in WORKING_JOB_STATUSES or job.celery_task_id != task_id:
            raise TrainingRepositoryError("job_not_owned", "This task no longer owns the training job", 409)
        return job

    def touch_heartbeat(self, job: TrainingJobRecord) -> None:
        job.heartbeat_at = _utcnow()
        self._commit()

    def pending_worker_documents(self, job_id: str) -> list[tuple[TrainingJobDocumentRecord, UploadRecord]]:
        """Documents a (re)started worker still has to process; completed ones are skipped."""
        return [
            (job_document, upload)
            for job_document, upload in self.get_job_documents(job_id)
            if job_document.status not in TERMINAL_DOCUMENT_STATUSES
        ]

    def get_job_document(self, job_id: str, job_document_id: str) -> TrainingJobDocumentRecord:
        job_document = self._session.get(TrainingJobDocumentRecord, job_document_id)
        if job_document is None or job_document.job_id != job_id:
            raise TrainingRepositoryError("training_record_missing", "Training document record was not found", 404)
        return job_document

    def mark_job_started(self, job: TrainingJobRecord) -> None:
        job.status = "processing"
        job.started_at = _utcnow()
        self._commit()

    def mark_document_processing(self, job_document_id: str, chatbot_id: str, upload_id: str) -> None:
        now = _utcnow()
        job_document = self._session.get(TrainingJobDocumentRecord, job_document_id)
        chatbot_document = self._get_chatbot_document(chatbot_id, upload_id)
        if job_document is None or chatbot_document is None:
            raise TrainingRepositoryError("training_record_missing", "Training document record was not found", 404)
        job_document.status = "processing"
        job_document.updated_at = now
        chatbot_document.status = "processing"
        chatbot_document.updated_at = now
        self._commit()

    def clear_existing_chunks(self, chatbot_id: str, upload_id: str) -> None:
        """Remove partial SQL chunk rows before retrying an incomplete upload."""
        self._session.query(TrainingChunkRecord).filter_by(chatbot_id=chatbot_id, upload_id=upload_id).delete()
        self._commit()

    def mark_document_completed(
        self,
        *,
        job_document_id: str,
        chatbot_id: str,
        upload_id: str,
        chunks: list[dict[str, object]],
    ) -> None:
        now = _utcnow()
        job_document = self._session.get(TrainingJobDocumentRecord, job_document_id)
        chatbot_document = self._get_chatbot_document(chatbot_id, upload_id)
        if job_document is None or chatbot_document is None:
            raise TrainingRepositoryError("training_record_missing", "Training document record was not found", 404)
        self._session.query(TrainingChunkRecord).filter_by(chatbot_id=chatbot_id, upload_id=upload_id).delete()
        for chunk in chunks:
            self._session.add(
                TrainingChunkRecord(
                    id=str(uuid4()),
                    tenant_id=str(chunk["tenant_id"]),
                    user_id=str(chunk["user_id"]),
                    chatbot_id=chatbot_id,
                    upload_id=upload_id,
                    source_name=str(chunk["source_name"]),
                    chunk_index=int(chunk["chunk_index"]),
                    content=str(chunk["content"]),
                    metadata_json=dict(chunk["metadata"]),
                    embedding_model=str(chunk["embedding_model"]),
                    vector_id=str(chunk["vector_id"]),
                )
            )
        job_document.status = "completed"
        job_document.chunk_count = len(chunks)
        job_document.failure_code = None
        job_document.updated_at = now
        chatbot_document.status = "completed"
        chatbot_document.chunk_count = len(chunks)
        chatbot_document.failure_code = None
        chatbot_document.updated_at = now
        self._commit()

    def mark_document_failed(
        self,
        job_document_id: str,
        chatbot_id: str,
        upload_id: str,
        failure_code: str,
    ) -> None:
        now = _utcnow()
        job_document = self._session.get(TrainingJobDocumentRecord, job_document_id)
        chatbot_document = self._get_chatbot_document(chatbot_id, upload_id)
        if job_document is None or chatbot_document is None:
            return
        job_document.status = "failed"
        job_document.failure_code = failure_code
        job_document.updated_at = now
        chatbot_document.status = "failed"
        chatbot_document.failure_code = failure_code
        chatbot_document.updated_at = now
        self._commit()

    def finish_job(self, job_id: str) -> None:
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None:
            return
        # Documents the worker never saw (their upload was deleted mid-job) cannot be trained.
        self._close_open_documents(job, "failed", "upload_unavailable", commit=False)
        documents = self._job_document_rows(job_id)
        job.completed_documents = sum(document.status == "completed" for document in documents)
        job.failed_documents = sum(document.status == "failed" for document in documents)
        if job.failed_documents == 0:
            job.status = "completed"
        elif job.completed_documents:
            job.status = "completed_with_errors"
        else:
            job.status = "failed"
        job.finished_at = _utcnow()
        chatbot = self._session.get(ChatbotRecord, job.chatbot_id)
        if chatbot is not None:
            chatbot.status = "trained" if job.completed_documents else "training_failed"
            chatbot.updated_at = job.finished_at
        self._commit()

    def finalize_cancelled(self, job_id: str) -> None:
        """Mark a cancelled job and every unfinished document as cancelled."""
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None or job.status in TERMINAL_JOB_STATUSES:
            return
        self._close_open_documents(job, "cancelled", None, commit=False)
        documents = self._job_document_rows(job_id)
        job.completed_documents = sum(document.status == "completed" for document in documents)
        job.failed_documents = sum(document.status == "failed" for document in documents)
        job.status = "cancelled"
        job.finished_at = _utcnow()
        self._refresh_chatbot_status(job.chatbot_id, job.finished_at)
        self._commit()

    def mark_job_failed(self, job_id: str, failure_code: str) -> None:
        """Mark an unrecoverable job failure with a safe code.

        Unfinished documents fail too, so a later train request can pick them up again.
        """
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None or job.status in TERMINAL_JOB_STATUSES:
            return
        self._close_open_documents(job, "failed", failure_code, commit=False)
        documents = self._job_document_rows(job_id)
        job.completed_documents = sum(document.status == "completed" for document in documents)
        job.failed_documents = sum(document.status == "failed" for document in documents)
        job.status = "failed"
        job.error_code = failure_code
        job.finished_at = _utcnow()
        self._refresh_chatbot_status(job.chatbot_id, job.finished_at)
        self._commit()

    # ------------------------------------------------------------------ sweeper

    def find_undispatched_jobs(self, redispatch_before: datetime) -> list[TrainingJobRecord]:
        """Queued jobs whose send to Redis failed, or that waited too long to be picked up."""
        return list(
            self._session.scalars(
                select(TrainingJobRecord).where(
                    TrainingJobRecord.status == "queued",
                    or_(
                        TrainingJobRecord.dispatched_at.is_(None),
                        TrainingJobRecord.dispatched_at < redispatch_before,
                    ),
                )
            ).all()
        )

    def find_stale_jobs(self, stale_before: datetime) -> list[TrainingJobRecord]:
        """Processing or cancelling jobs whose worker stopped sending heartbeats."""
        return list(
            self._session.scalars(
                select(TrainingJobRecord).where(
                    TrainingJobRecord.status.in_(tuple(WORKING_JOB_STATUSES)),
                    or_(TrainingJobRecord.heartbeat_at.is_(None), TrainingJobRecord.heartbeat_at < stale_before),
                )
            ).all()
        )

    def requeue_job(self, job_id: str) -> None:
        """Put a job whose worker died back to queued; completed documents are kept."""
        job = self._session.get(TrainingJobRecord, job_id)
        if job is None or job.status != "processing":
            return
        now = _utcnow()
        for job_document in self._job_document_rows(job_id):
            if job_document.status == "processing":
                job_document.status = "queued"
                job_document.updated_at = now
                chatbot_document = self._get_chatbot_document(job.chatbot_id, job_document.upload_id)
                if chatbot_document is not None:
                    chatbot_document.status = "queued"
                    chatbot_document.updated_at = now
        job.status = "queued"
        job.celery_task_id = None
        job.worker_id = None
        job.heartbeat_at = None
        job.dispatched_at = None
        self._commit()

    # ------------------------------------------------------------------ helpers

    def _job_document_rows(self, job_id: str) -> list[TrainingJobDocumentRecord]:
        return list(
            self._session.scalars(
                select(TrainingJobDocumentRecord)
                .where(TrainingJobDocumentRecord.job_id == job_id)
                .order_by(TrainingJobDocumentRecord.updated_at, TrainingJobDocumentRecord.upload_id)
            ).all()
        )

    def _close_open_documents(
        self,
        job: TrainingJobRecord,
        status: str,
        failure_code: str | None,
        *,
        commit: bool,
    ) -> None:
        now = _utcnow()
        for job_document in self._job_document_rows(job.id):
            if job_document.status in TERMINAL_DOCUMENT_STATUSES:
                continue
            job_document.status = status
            job_document.failure_code = failure_code
            job_document.updated_at = now
            chatbot_document = self._get_chatbot_document(job.chatbot_id, job_document.upload_id)
            if chatbot_document is not None and chatbot_document.status in {"queued", "processing"}:
                chatbot_document.status = status
                chatbot_document.failure_code = failure_code
                chatbot_document.updated_at = now
        if commit:
            self._commit()

    def _refresh_chatbot_status(self, chatbot_id: str, now: datetime) -> None:
        """Keep the chatbot usable if any of its documents are trained."""
        chatbot = self._session.get(ChatbotRecord, chatbot_id)
        if chatbot is None:
            return
        has_trained = self._session.scalar(
            select(func.count())
            .select_from(ChatbotDocumentRecord)
            .where(ChatbotDocumentRecord.chatbot_id == chatbot_id, ChatbotDocumentRecord.status == "completed")
        )
        if has_trained:
            chatbot.status = "trained"
        elif chatbot.status != "new":
            chatbot.status = "training_failed"
        chatbot.updated_at = now

    def _get_chatbot_document(self, chatbot_id: str, upload_id: str) -> ChatbotDocumentRecord | None:
        return self._session.scalar(
            select(ChatbotDocumentRecord).where(
                ChatbotDocumentRecord.chatbot_id == chatbot_id,
                ChatbotDocumentRecord.upload_id == upload_id,
            )
        )

    def _commit(self) -> None:
        try:
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
