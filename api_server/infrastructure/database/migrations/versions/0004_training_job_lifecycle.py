"""Track Celery dispatch, worker ownership, heartbeats, and cancellation on training jobs."""

from alembic import op
import sqlalchemy as sa

revision = "0004_training_job_lifecycle"
down_revision = "0003_training"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add lifecycle columns used by the Celery worker callbacks and the sweeper."""
    op.add_column("training_jobs", sa.Column("celery_task_id", sa.String(length=64), nullable=True))
    op.add_column("training_jobs", sa.Column("worker_id", sa.String(length=255), nullable=True))
    op.add_column("training_jobs", sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("training_jobs", sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("training_jobs", sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("training_jobs", sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_training_jobs_status", "training_jobs", ["status"])


def downgrade() -> None:
    """Remove lifecycle columns (batch mode so SQLite can drop columns)."""
    op.drop_index("ix_training_jobs_status", table_name="training_jobs")
    with op.batch_alter_table("training_jobs") as batch:
        batch.drop_column("cancel_requested_at")
        batch.drop_column("heartbeat_at")
        batch.drop_column("dispatched_at")
        batch.drop_column("attempts")
        batch.drop_column("worker_id")
        batch.drop_column("celery_task_id")
