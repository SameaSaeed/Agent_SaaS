"""Send training tasks to Redis for the Celery server (producer side only).

The API never imports or runs task code: it publishes by task *name* from
``shared.contracts.tasks``. The Celery server owns the implementations.
"""

import logging
from functools import lru_cache
from uuid import uuid4

from celery import Celery

from shared.config.config import Settings, drop_celery_env_overrides, settings
from shared.contracts.tasks import RUN_TRAINING_JOB, TRAINING_QUEUE

logger = logging.getLogger(__name__)


def create_producer(config: Settings = settings) -> Celery:
    """Build a Celery client that can only publish (no task modules, no result backend)."""
    # Local Redis or AWS ElastiCache, chosen at runtime by REDIS_TARGET.
    drop_celery_env_overrides()
    producer = Celery("api_server_producer", broker=config.redis_url)
    producer.conf.update(
        task_serializer="json",
        accept_content=["json"],
        broker_connection_timeout=config.CELERY_PUBLISH_TIMEOUT_SECONDS,
        broker_connection_retry_on_startup=False,
        # Fail fast when Redis is down; the job stays queued and the sweeper re-sends it.
        task_publish_retry=True,
        task_publish_retry_policy={
            "max_retries": 2,
            "interval_start": 0,
            "interval_step": 0.5,
            "interval_max": 1,
        },
        broker_transport_options={"socket_connect_timeout": config.CELERY_PUBLISH_TIMEOUT_SECONDS},
    )
    if config.redis_ssl_options:
        producer.conf.broker_use_ssl = config.redis_ssl_options
    return producer


class CeleryJobDispatcher:
    """Adapter that implements ``JobDispatcher`` with Celery + Redis."""

    def __init__(self, producer: Celery) -> None:
        self._producer = producer

    def dispatch_training_job(self, job_id: str) -> str:
        """Publish ``training.run_job`` and return the Celery task id.

        Raises when Redis cannot be reached; callers keep the job queued.
        """
        task_id = str(uuid4())
        self._producer.send_task(
            RUN_TRAINING_JOB,
            args=[job_id],
            queue=TRAINING_QUEUE,
            task_id=task_id,
        )
        logger.info("Training job sent to Celery", extra={"job_id": job_id, "task_id": task_id})
        return task_id


@lru_cache(maxsize=1)
def get_celery_dispatcher() -> CeleryJobDispatcher:
    """Process-wide dispatcher; the Celery client keeps a connection pool."""
    return CeleryJobDispatcher(create_producer(settings))
