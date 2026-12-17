"""Contract between the API server and the Celery server.

This file is kept identical in ``api_server/shared/contracts/tasks.py`` and
``celery_server/shared/contracts/tasks.py``. The API sends tasks by these names
only, so it never imports the worker's training pipeline.

Task messages carry only IDs; all job data is fetched from the API when the
worker claims the job, so a message can never be stale or oversized.
"""

TRAINING_QUEUE = "training"
MAINTENANCE_QUEUE = "maintenance"

# args: [job_id]
RUN_TRAINING_JOB = "training.run_job"
# args: []  (scheduled by Celery beat)
SWEEP_TRAINING_JOBS = "training.sweep"

# Header the Celery server uses to authenticate its callbacks to the API.
INTERNAL_TOKEN_HEADER = "X-Internal-Token"

# Final outcomes a worker can report for a job.
OUTCOME_FINISHED = "finished"
OUTCOME_CANCELLED = "cancelled"
OUTCOME_FAILED = "failed"
