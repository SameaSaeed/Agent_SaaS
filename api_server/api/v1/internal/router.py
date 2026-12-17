"""Callbacks from the Celery server. Only the API server touches the SQLite database,
so the worker claims jobs, reports progress, and finishes jobs through these routes.

Every route requires the shared ``X-Internal-Token`` and the caller's Celery ``task_id``.
A worker that no longer owns the job (it was cancelled, recovered by the sweeper, or
taken by another worker) gets ``409 job_not_owned`` and must stop.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.v1.internal.schemas import (
    ClaimRequest,
    ClaimResponse,
    DocumentCompletedRequest,
    DocumentFailedRequest,
    FinishRequest,
    FinishResponse,
    SweepResponse,
    WorkerAck,
    WorkerDocumentPayload,
    WorkerIdentity,
)
from app.dependencies import get_db_session, require_internal_token
from app.factories import get_job_dispatcher, get_training_worker_coordinator
from infrastructure.database.training_repository import TrainingRepositoryError
from modules.chatbots.training import JobDispatcher, TrainingWorkerCoordinator

router = APIRouter(
    prefix="/training/jobs",
    tags=["internal"],
    dependencies=[Depends(require_internal_token)],
)
logger = logging.getLogger(__name__)

SessionDep = Annotated[Session, Depends(get_db_session)]
CoordinatorDep = Annotated[TrainingWorkerCoordinator, Depends(get_training_worker_coordinator)]


async def _call(function, *args, **kwargs):
    """Run a blocking DB operation and translate errors into safe HTTP responses."""
    try:
        return await run_in_threadpool(function, *args, **kwargs)
    except TrainingRepositoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
    except SQLAlchemyError as exc:
        logger.exception("Internal training callback failed on the database")
        raise HTTPException(
            status_code=503,
            detail={"code": "database_unavailable", "message": "Training state is unavailable"},
        ) from exc


@router.post("/sweep", response_model=SweepResponse)
async def sweep_training_jobs(
    session: SessionDep,
    coordinator: CoordinatorDep,
    dispatcher: Annotated[JobDispatcher, Depends(get_job_dispatcher)],
) -> SweepResponse:
    """Recover stuck jobs. Called by the Celery beat schedule every few minutes."""
    report = await _call(coordinator.sweep, session, dispatcher)
    return SweepResponse(
        redispatched=report.redispatched,
        requeued=report.requeued,
        cancelled=report.cancelled,
        failed=report.failed,
    )


@router.post("/{job_id}/claim", response_model=ClaimResponse)
async def claim_training_job(job_id: str, payload: ClaimRequest, session: SessionDep, coordinator: CoordinatorDep) -> ClaimResponse:
    """Give the job to this task. 409 means: do not run it (owned elsewhere, cancelled, or finished)."""
    job = await _call(coordinator.claim_job, session, job_id, task_id=payload.task_id, worker_id=payload.worker_id)
    if job is None:
        raise HTTPException(status_code=409, detail={"code": "job_not_claimable", "message": "Training job cannot be claimed"})
    return ClaimResponse(
        job_id=job.job_id,
        tenant_id=job.tenant_id,
        user_id=job.user_id,
        chatbot_id=job.chatbot_id,
        strategy_config=job.strategy_config,
        total_documents=job.total_documents,
        documents=[WorkerDocumentPayload(**document.__dict__) for document in job.documents],
    )


@router.post("/{job_id}/heartbeat", response_model=WorkerAck)
async def training_heartbeat(job_id: str, payload: WorkerIdentity, session: SessionDep, coordinator: CoordinatorDep) -> WorkerAck:
    cancel = await _call(coordinator.heartbeat, session, job_id, task_id=payload.task_id)
    return WorkerAck(cancel_requested=cancel)


@router.post("/{job_id}/documents/{job_document_id}/processing", response_model=WorkerAck)
async def training_document_processing(
    job_id: str,
    job_document_id: str,
    payload: WorkerIdentity,
    session: SessionDep,
    coordinator: CoordinatorDep,
) -> WorkerAck:
    cancel = await _call(coordinator.document_processing, session, job_id, job_document_id, task_id=payload.task_id)
    return WorkerAck(cancel_requested=cancel)


@router.post("/{job_id}/documents/{job_document_id}/completed", response_model=WorkerAck)
async def training_document_completed(
    job_id: str,
    job_document_id: str,
    payload: DocumentCompletedRequest,
    session: SessionDep,
    coordinator: CoordinatorDep,
) -> WorkerAck:
    cancel = await _call(
        coordinator.document_completed,
        session,
        job_id,
        job_document_id,
        task_id=payload.task_id,
        chunks=[chunk.model_dump() for chunk in payload.chunks],
    )
    return WorkerAck(cancel_requested=cancel)


@router.post("/{job_id}/documents/{job_document_id}/failed", response_model=WorkerAck)
async def training_document_failed(
    job_id: str,
    job_document_id: str,
    payload: DocumentFailedRequest,
    session: SessionDep,
    coordinator: CoordinatorDep,
) -> WorkerAck:
    cancel = await _call(
        coordinator.document_failed,
        session,
        job_id,
        job_document_id,
        task_id=payload.task_id,
        failure_code=payload.failure_code,
    )
    return WorkerAck(cancel_requested=cancel)


@router.post("/{job_id}/finish", response_model=FinishResponse)
async def finish_training_job(job_id: str, payload: FinishRequest, session: SessionDep, coordinator: CoordinatorDep) -> FinishResponse:
    job = await _call(
        coordinator.finish,
        session,
        job_id,
        task_id=payload.task_id,
        outcome=payload.outcome,
        error_code=payload.error_code,
    )
    return FinishResponse(job_id=job.id, status=job.status)
