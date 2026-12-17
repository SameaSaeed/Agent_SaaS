"""Payloads exchanged with the Celery server (internal, not public)."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class WorkerIdentity(BaseModel):
    """Every worker call names the Celery task, so stale workers can be rejected."""

    task_id: str = Field(min_length=1, max_length=64)


class ClaimRequest(WorkerIdentity):
    worker_id: str = Field(min_length=1, max_length=255)


class WorkerDocumentPayload(BaseModel):
    job_document_id: str
    upload_id: str
    filename: str
    source_type: str
    storage_key: str | None = None
    source_url: str | None = None


class ClaimResponse(BaseModel):
    job_id: str
    tenant_id: str
    user_id: str
    chatbot_id: str
    strategy_config: dict[str, Any]
    total_documents: int
    documents: list[WorkerDocumentPayload]


class WorkerAck(BaseModel):
    """Returned on every progress call; ``cancel_requested`` tells the worker to stop."""

    cancel_requested: bool


class ChunkPayload(BaseModel):
    tenant_id: str
    user_id: str
    source_name: str = ""
    chunk_index: int = Field(ge=0)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding_model: str = Field(min_length=1, max_length=128)
    vector_id: str = Field(min_length=1, max_length=36)


class DocumentCompletedRequest(WorkerIdentity):
    chunks: list[ChunkPayload] = Field(min_length=1)


class DocumentFailedRequest(WorkerIdentity):
    failure_code: str = Field(min_length=1, max_length=64)


class FinishRequest(WorkerIdentity):
    outcome: Literal["finished", "cancelled", "failed"]
    error_code: str | None = Field(default=None, max_length=64)


class FinishResponse(BaseModel):
    job_id: str
    status: str


class SweepResponse(BaseModel):
    redispatched: list[str]
    requeued: list[str]
    cancelled: list[str]
    failed: list[str]
