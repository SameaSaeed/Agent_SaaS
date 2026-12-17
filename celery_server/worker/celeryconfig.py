"""Celery settings for the training workers.

Production choices:
* ``task_acks_late`` + ``task_reject_on_worker_lost``: a job leaves Redis only after it
  finishes, so a crashed or killed worker's job is delivered again.
* ``worker_prefetch_multiplier = 1``: long jobs; never let one worker hold several.
* ``visibility_timeout`` > hard time limit: Redis must not re-deliver a job that is
  still running.
* ``worker_max_tasks_per_child``: recycle processes to release memory from PDF/OCR work.
"""

from kombu import Queue

from shared.config.config import drop_celery_env_overrides, settings
from shared.contracts.tasks import MAINTENANCE_QUEUE, RUN_TRAINING_JOB, SWEEP_TRAINING_JOBS, TRAINING_QUEUE

# Local Redis or AWS ElastiCache, chosen at runtime by REDIS_TARGET in config.
drop_celery_env_overrides()
broker_url = settings.redis_url
# TLS for ElastiCache (rediss://); False for plain local Redis.
broker_use_ssl = settings.redis_ssl_options or False
broker_connection_retry_on_startup = True
broker_transport_options = {"visibility_timeout": settings.CELERY_VISIBILITY_TIMEOUT_SECONDS}

# Job state lives in the API server's database, not in a Celery result backend.
result_backend = None
task_ignore_result = True

task_serializer = "json"
accept_content = ["json"]
timezone = "UTC"
enable_utc = True

task_acks_late = True
task_reject_on_worker_lost = True
worker_prefetch_multiplier = 1
worker_max_tasks_per_child = 50
task_soft_time_limit = settings.TRAINING_SOFT_TIME_LIMIT_SECONDS
task_time_limit = settings.TRAINING_TIME_LIMIT_SECONDS

task_default_queue = TRAINING_QUEUE
task_queues = (Queue(TRAINING_QUEUE), Queue(MAINTENANCE_QUEUE))
task_routes = {
    RUN_TRAINING_JOB: {"queue": TRAINING_QUEUE},
    SWEEP_TRAINING_JOBS: {"queue": MAINTENANCE_QUEUE},
}

# Run exactly ONE beat process across all Celery machines.
beat_schedule = {
    "sweep-training-jobs": {
        "task": SWEEP_TRAINING_JOBS,
        "schedule": float(settings.TRAINING_SWEEP_INTERVAL_SECONDS),
        # Drop a sweep that waited longer than one interval; the next one will run.
        "options": {"queue": MAINTENANCE_QUEUE, "expires": float(settings.TRAINING_SWEEP_INTERVAL_SECONDS)},
    },
}

worker_hijack_root_logger = False
