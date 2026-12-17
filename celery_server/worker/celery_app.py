"""Celery application for the training server.

Run from the ``celery_server`` folder:

    celery -A worker.celery_app worker -Q training -c 4 -l info
    celery -A worker.celery_app worker -Q maintenance -c 1 -l info
    celery -A worker.celery_app beat -l info          # exactly one instance

On Windows add ``--pool=solo`` to the worker command (prefork is not supported there).
"""

import logging

from celery import Celery
from celery.signals import setup_logging, worker_ready

from shared.config.config import settings
from shared.logging import configure_logging

celery_app = Celery("celery_server", include=["worker.tasks.training", "worker.tasks.maintenance"])
celery_app.config_from_object("worker.celeryconfig")


@setup_logging.connect
def _configure_logging(**_: object) -> None:
    """Use the project's log format instead of Celery's default."""
    configure_logging(settings.LOG_LEVEL)


@worker_ready.connect
def _log_runtime_targets(**_: object) -> None:
    """Show which Redis this worker uses (no secrets)."""
    logging.getLogger(__name__).info(f"Celery worker ready: redis={settings.redis_description} api={settings.API_INTERNAL_URL}")


app = celery_app
