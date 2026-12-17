"""Tenant-scoped upload record persistence."""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from shared.schemas.models import TenantContext
from infrastructure.database.upload_models import UploadRecord


class UploadRepository:
    """Persist upload metadata using a request-scoped SQLAlchemy session."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        context: TenantContext,
        *,
        source_type: str,
        filename: str,
        content_type: str,
        size_bytes: int,
        storage_key: str | None,
        status: str,
        source_url: str | None = None,
        failure_code: str | None = None,
    ) -> UploadRecord:
        """Create and commit one upload record scoped to the verified tenant."""
        record = UploadRecord(
            id=str(uuid4()),
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            source_type=source_type,
            source_url=source_url,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            storage_provider="backblaze",
            storage_key=storage_key,
            status=status,
            failure_code=failure_code,
        )
        self._session.add(record)
        try:
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return record

    def get_for_tenant(self, context: TenantContext, upload_id: str) -> UploadRecord | None:
        """Get an upload only when both tenant and actor ownership match."""
        statement = select(UploadRecord).where(
            UploadRecord.id == upload_id,
            UploadRecord.tenant_id == context.tenant_id,
            UploadRecord.user_id == context.user_id,
            UploadRecord.deleted_at.is_(None),
        )
        return self._session.scalar(statement)

    def soft_delete(self, context: TenantContext, upload_id: str) -> UploadRecord | None:
        """Hide a record from active API lookups without deleting its B2 object."""
        record = self.get_for_tenant(context, upload_id)
        if record is None:
            return None
        record.deleted_at = datetime.now(timezone.utc)
        record.updated_at = record.deleted_at
        try:
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return record

    def mark_completed(
        self,
        record: UploadRecord,
        etag: str | None,
        storage_key: str,
    ) -> UploadRecord:
        """Mark a verified uploaded object complete."""
        record.status = "completed"
        record.etag = etag
        record.storage_key = storage_key
        record.failure_code = None
        record.updated_at = datetime.now(timezone.utc)
        try:
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return record

    def mark_failed(self, record: UploadRecord, failure_code: str) -> UploadRecord:
        """Mark one item failed using a non-sensitive error code."""
        record.status = "failed"
        record.failure_code = failure_code
        record.updated_at = datetime.now(timezone.utc)
        try:
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return record
