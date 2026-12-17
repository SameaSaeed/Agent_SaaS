"""SQLAlchemy models for chatbot ownership and incremental training state."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from infrastructure.database.upload_models import Base


class ChatbotRecord(Base):
    """Minimal tenant-owned chatbot record created by the train API."""

    __tablename__ = "chatbots"
    __table_args__ = (Index("ix_chatbots_owner", "tenant_id", "user_id"),)

    chatbot_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="new")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class TrainingJobRecord(Base):
    """Background training job state and progress counters."""

    __tablename__ = "training_jobs"
    __table_args__ = (
        Index("ix_training_jobs_owner_created", "tenant_id", "user_id", "created_at"),
        Index("ix_training_jobs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    chatbot_id: Mapped[str] = mapped_column(String(128), ForeignKey("chatbots.chatbot_id"), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    strategy_config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    total_documents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_documents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_documents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Celery task currently allowed to work on this job; callbacks from any other task are rejected.
    celery_task_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Number of times a worker has claimed (started) this job.
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    # When the task was last handed to Redis; NULL means the send failed and the sweeper must re-send.
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Last sign of life from the worker; stale means the worker died.
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class TrainingJobDocumentRecord(Base):
    """One upload's outcome in one background training job."""

    __tablename__ = "training_job_documents"
    __table_args__ = (UniqueConstraint("job_id", "upload_id", name="uq_training_job_upload"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("training_jobs.id", ondelete="CASCADE"), nullable=False)
    upload_id: Mapped[str] = mapped_column(String(36), ForeignKey("uploads.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class ChatbotDocumentRecord(Base):
    """Incremental per-chatbot training status for an uploaded source."""

    __tablename__ = "chatbot_documents"
    __table_args__ = (
        UniqueConstraint("chatbot_id", "upload_id", name="uq_chatbot_upload"),
        Index("ix_chatbot_documents_status", "chatbot_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    chatbot_id: Mapped[str] = mapped_column(String(128), ForeignKey("chatbots.chatbot_id"), nullable=False)
    upload_id: Mapped[str] = mapped_column(String(36), ForeignKey("uploads.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class TrainingChunkRecord(Base):
    """Chunk text and vector reference persisted for audit and retrieval."""

    __tablename__ = "training_chunks"
    __table_args__ = (
        UniqueConstraint("chatbot_id", "upload_id", "source_name", "chunk_index", name="uq_training_chunk_source"),
        Index("ix_training_chunks_chatbot_owner", "tenant_id", "user_id", "chatbot_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    chatbot_id: Mapped[str] = mapped_column(String(128), ForeignKey("chatbots.chatbot_id"), nullable=False)
    upload_id: Mapped[str] = mapped_column(String(36), ForeignKey("uploads.id"), nullable=False)
    source_name: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    vector_id: Mapped[str] = mapped_column(String(36), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
