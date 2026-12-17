"""``training.run_job``: run one training job sent by the API server."""

import logging
import os
import socket

from infrastructure.messaging.api_client import TrainingApiClient, TrainingApiUnavailableError
from infrastructure.storage.adapters import BackblazeStorageAdapter
from modules.chatbots.training import TrainingService
from shared.config.config import settings
from shared.contracts.tasks import RUN_TRAINING_JOB
from worker.celery_app import celery_app
from worker.runtime import run_async

logger = logging.getLogger(__name__)


def worker_id() -> str:
    """Identify this process in the job record (useful when debugging a stuck job)."""
    return f"{socket.gethostname()}:{os.getpid()}"


def build_training_service() -> TrainingService:
    """New service per job, so async clients never outlive their event loop."""
    return TrainingService(BackblazeStorageAdapter())


async def _run(job_id: str, task_id: str) -> str:
    async with TrainingApiClient.from_settings(task_id=task_id) as api:
        return await build_training_service().run_job(job_id, api, worker_id=worker_id())


@celery_app.task(
    name=RUN_TRAINING_JOB,
    bind=True,
    # API server down: retry later. The retry keeps the same task id, so it may reclaim
    # the job and resumes from the documents that are not completed yet.
    autoretry_for=(TrainingApiUnavailableError,),
    retry_backoff=30,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=settings.TRAINING_TASK_MAX_RETRIES,
)
def run_training_job(self, job_id: str) -> str:
    logger.info("Training task received", extra={"job_id": job_id, "task_id": self.request.id, "retries": self.request.retries})
    return run_async(_run(job_id, self.request.id))
