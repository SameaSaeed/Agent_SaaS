"""``training.sweep``: ask the API server to recover stuck jobs (scheduled by beat).

The recovery rules live on the API server because it owns the database:
re-send jobs that never reached Redis, re-queue jobs whose worker died,
and finalize cancels whose worker is gone.
"""

import logging

from infrastructure.messaging.api_client import TrainingApiClient, TrainingApiUnavailableError
from shared.contracts.tasks import SWEEP_TRAINING_JOBS
from worker.celery_app import celery_app
from worker.runtime import run_async

logger = logging.getLogger(__name__)


async def _sweep() -> dict[str, list[str]]:
    async with TrainingApiClient.from_settings() as api:
        return await api.sweep()


@celery_app.task(name=SWEEP_TRAINING_JOBS, ignore_result=True)
def sweep_training_jobs() -> dict[str, list[str]] | None:
    try:
        report = run_async(_sweep())
    except TrainingApiUnavailableError:
        # The next scheduled sweep will try again.
        logger.warning("Training sweep skipped: API server unavailable")
        return None
    if any(report.values()):
        logger.info("Training sweep recovered jobs", extra={key: len(value) for key, value in report.items()})
    return report
