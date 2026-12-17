"""Start and inspect incremental document-training jobs."""

import logging
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.dependencies import get_db_session, get_development_context, get_identity_context
from app.factories import get_training_service
from api.v1.chatbots.schemas import (
    ChunkingRequest,
    TrainAcceptedResponse,
    TrainRequest,
    TrainingDocumentResult,
    TrainingJobListResponse,
    TrainingJobResponse,
    TrainingJobStatusFilter,
    TrainingJobSummary,
)
from infrastructure.database.training_repository import TrainingRepositoryError
from modules.chatbots.training import TrainingService
from modules.chunking.base import ChunkingConfig
from shared.schemas.models import TenantContext
from modules.chunking.markdown import DEFAULT_MAX_TOKENS, DEFAULT_MIN_TOKENS, DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS

router = APIRouter(prefix="/train", tags=["training"])
logger = logging.getLogger(__name__)


def _identity(payload: TrainRequest) -> TenantContext:
    try:
        context = get_development_context(payload.userid, payload.role)
    except HTTPException:
        raise
    if payload.role not in context.roles:
        raise HTTPException(status_code=403, detail={"code": "role_not_allowed", "message": "Role is not allowed"})
    return context


def _chunking_config(request: ChunkingRequest) -> ChunkingConfig:
    defaults = {
        "fixed": {"chunk_size": 1000, "overlap": 0},
        "recursive": {"chunk_size": 500, "overlap": 100},
        "semantic": {"chunk_size": 1000, "overlap": 0},
        "agentic": {"chunk_size": 1000, "overlap": 0},
        "hierarchical": {"chunk_size": 1200, "overlap": 100, "max_chunk_size": 1200},
        "sentence": {"chunk_size": 500, "overlap": 0},
        "markdown": {
            "chunk_size": DEFAULT_TARGET_TOKENS,
            "overlap": DEFAULT_OVERLAP_TOKENS,
            "max_chunk_size": DEFAULT_MAX_TOKENS,
        },
    }[request.strategy]
    return ChunkingConfig(
        strategy=request.strategy,
        chunk_size=getattr(request, "chunk_size", defaults["chunk_size"]),
        overlap=getattr(request, "overlap", defaults["overlap"]),
        min_chunk_size=getattr(request, "min_chunk_size", 200),
        max_chunk_size=getattr(request, "max_chunk_size", defaults.get("max_chunk_size", 1000)),
        breakpoint_percentile=getattr(request, "breakpoint_percentile", 95.0),
    )


@router.post(
    "",
    response_model=TrainAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    description="For a form that reveals strategy-specific parameters, open the [training playground](/training-playground).",
)
async def start_training(
    payload: Annotated[
        TrainRequest,
        Body(
            openapi_examples={
                "fixed": {
                    "summary": "Fixed-size chunking",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {"strategy": "fixed", "chunk_size": 1000, "overlap": 0},
                    },
                },
                "recursive": {
                    "summary": "Recursive chunking (default)",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {"strategy": "recursive", "chunk_size": 500, "overlap": 100},
                    },
                },
                "semantic": {
                    "summary": "Semantic chunking",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {
                            "strategy": "semantic",
                            "min_chunk_size": 1500,
                            "max_chunk_size": 10000,
                            "breakpoint_percentile": 95,
                        },
                    },
                },
                "agentic": {
                    "summary": "Agentic chunking",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {"strategy": "agentic", "min_chunk_size": 200, "max_chunk_size": 1000},
                    },
                },
                "hierarchical": {
                    "summary": "Hierarchical chunking",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {
                            "strategy": "hierarchical",
                            "chunk_size": 1200,
                            "overlap": 100,
                            "min_chunk_size": 200,
                            "max_chunk_size": 1200,
                        },
                    },
                },
                "sentence": {
                    "summary": "Sentence chunking",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {"strategy": "sentence", "chunk_size": 500},
                    },
                },
                "markdown": {
                    "summary": "Markdown structure-aware chunking (token sizes)",
                    "value": {
                        "userid": "user-123",
                        "role": "admin",
                        "chunking": {
                            "strategy": "markdown",
                            "chunk_size": DEFAULT_TARGET_TOKENS,
                            "max_chunk_size": DEFAULT_MAX_TOKENS,
                            "overlap": DEFAULT_OVERLAP_TOKENS,
                            "min_chunk_size": DEFAULT_MIN_TOKENS,
                        },
                    },
                },
            }
        ),
    ],
    session: Annotated[Session, Depends(get_db_session)],
    service: Annotated[TrainingService, Depends(get_training_service)],
) -> TrainAcceptedResponse:
    """Queue new uploads for the user's chatbot (create random id on first train)."""
    context = _identity(payload)
    try:
        job = await run_in_threadpool(
            service.queue_job,
            context,
            session,
            role=payload.role,
            chunking=_chunking_config(payload.chunking),
            chatbot_id=payload.chatbot_id,
        )
    except TrainingRepositoryError as exc:
        logger.warning(
            "Training job rejected",
            extra={"code": exc.code, "userid": payload.userid, "chatbot_id": payload.chatbot_id},
        )
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
    except SQLAlchemyError as exc:
        logger.exception("Could not create training job", extra={"userid": payload.userid})
        raise HTTPException(status_code=503, detail={"code": "database_unavailable", "message": "Training could not be queued"}) from exc

    # Hand the committed job to the Celery server. If Redis is down the job stays
    # queued and the sweeper sends it later, so the request still succeeds.
    await run_in_threadpool(service.dispatch_job, session, job.id)
    return TrainAcceptedResponse(
        job_id=job.id,
        chatbot_id=job.chatbot_id,
        status=job.status,
        total_documents=job.total_documents,
        message="Training was accepted and will run in the background",
    )


def _summary(job) -> TrainingJobSummary:
    return TrainingJobSummary(
        job_id=job.id,
        chatbot_id=job.chatbot_id,
        status=job.status,
        total_documents=job.total_documents,
        completed_documents=job.completed_documents,
        failed_documents=job.failed_documents,
        error_code=job.error_code,
        attempts=job.attempts,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        cancel_requested_at=job.cancel_requested_at,
    )


def _repository_error(exc: TrainingRepositoryError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)})


def _database_unavailable(exc: SQLAlchemyError, message: str) -> HTTPException:
    logger.exception(message)
    return HTTPException(status_code=503, detail={"code": "database_unavailable", "message": message})


@router.get("", response_model=TrainingJobListResponse)
async def list_training_jobs(
    session: Annotated[Session, Depends(get_db_session)],
    context: Annotated[TenantContext, Depends(get_identity_context)],
    service: Annotated[TrainingService, Depends(get_training_service)],
    chatbot_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    status_filter: Annotated[TrainingJobStatusFilter | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TrainingJobListResponse:
    """List the caller's training jobs, newest first."""
    try:
        jobs, total = await run_in_threadpool(
            service.list_jobs,
            session,
            context,
            chatbot_id=chatbot_id,
            status=status_filter,
            limit=limit,
            offset=offset,
        )
    except SQLAlchemyError as exc:
        raise _database_unavailable(exc, "Training jobs are unavailable") from exc
    return TrainingJobListResponse(items=[_summary(job) for job in jobs], total=total, limit=limit, offset=offset)


@router.get("/{job_id}", response_model=TrainingJobResponse)
async def get_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    context: Annotated[TenantContext, Depends(get_identity_context)],
    service: Annotated[TrainingService, Depends(get_training_service)],
) -> TrainingJobResponse:
    """Return training progress, scoped to the development identity owner."""
    try:
        result = await run_in_threadpool(service.get_owned_job, session, context, job_id)
    except SQLAlchemyError as exc:
        raise _database_unavailable(exc, "Training status is unavailable") from exc
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "training_job_not_found", "message": "Training job was not found"})
    job, documents = result
    return TrainingJobResponse(
        **_summary(job).model_dump(),
        documents=[
            TrainingDocumentResult(
                upload_id=item.upload_id,
                status=item.status,
                chunk_count=item.chunk_count,
                failure_code=item.failure_code,
            )
            for item in documents
        ],
    )


@router.post("/{job_id}/cancel", response_model=TrainingJobSummary, status_code=status.HTTP_202_ACCEPTED)
async def cancel_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    context: Annotated[TenantContext, Depends(get_identity_context)],
    service: Annotated[TrainingService, Depends(get_training_service)],
) -> TrainingJobSummary:
    """Cancel a job. Queued jobs become ``cancelled`` at once; running jobs become
    ``cancelling`` and the worker stops at its next safe point (between documents)."""
    try:
        job = await run_in_threadpool(service.cancel_job, session, context, job_id)
    except TrainingRepositoryError as exc:
        raise _repository_error(exc) from exc
    except SQLAlchemyError as exc:
        raise _database_unavailable(exc, "Training job could not be cancelled") from exc
    return _summary(job)


@router.post("/{job_id}/retry", response_model=TrainAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def retry_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    context: Annotated[TenantContext, Depends(get_identity_context)],
    service: Annotated[TrainingService, Depends(get_training_service)],
) -> TrainAcceptedResponse:
    """Start a new job for the failed and cancelled documents of a finished job."""
    try:
        job = await run_in_threadpool(service.retry_job, session, context, job_id)
    except TrainingRepositoryError as exc:
        raise _repository_error(exc) from exc
    except SQLAlchemyError as exc:
        raise _database_unavailable(exc, "Training job could not be retried") from exc
    await run_in_threadpool(service.dispatch_job, session, job.id)
    return TrainAcceptedResponse(
        job_id=job.id,
        chatbot_id=job.chatbot_id,
        status=job.status,
        total_documents=job.total_documents,
        message="Retry was accepted and will run in the background",
    )


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
    context: Annotated[TenantContext, Depends(get_identity_context)],
    service: Annotated[TrainingService, Depends(get_training_service)],
) -> Response:
    """Delete a finished job's history. Trained chunks and vectors are kept."""
    try:
        await run_in_threadpool(service.delete_job, session, context, job_id)
    except TrainingRepositoryError as exc:
        raise _repository_error(exc) from exc
    except SQLAlchemyError as exc:
        raise _database_unavailable(exc, "Training job could not be deleted") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
