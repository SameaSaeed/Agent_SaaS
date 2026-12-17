"""Add chatbot ownership and background training state."""

from alembic import op
import sqlalchemy as sa

revision = "0003_training"
down_revision = "0002_soft_delete_uploads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create chatbot, job, source-status, and chunk tables."""
    op.create_table(
        "chatbots",
        sa.Column("chatbot_id", sa.String(length=128), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("chatbot_id"),
    )
    op.create_index("ix_chatbots_owner", "chatbots", ["tenant_id", "user_id"])
    op.create_table(
        "training_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("chatbot_id", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("strategy_config", sa.JSON(), nullable=False),
        sa.Column("total_documents", sa.Integer(), nullable=False),
        sa.Column("completed_documents", sa.Integer(), nullable=False),
        sa.Column("failed_documents", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["chatbot_id"], ["chatbots.chatbot_id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_training_jobs_owner_created", "training_jobs", ["tenant_id", "user_id", "created_at"])
    op.create_table(
        "training_job_documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("upload_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["training_jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["upload_id"], ["uploads.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "upload_id", name="uq_training_job_upload"),
    )
    op.create_table(
        "chatbot_documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("chatbot_id", sa.String(length=128), nullable=False),
        sa.Column("upload_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chatbot_id"], ["chatbots.chatbot_id"]),
        sa.ForeignKeyConstraint(["upload_id"], ["uploads.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("chatbot_id", "upload_id", name="uq_chatbot_upload"),
    )
    op.create_index("ix_chatbot_documents_status", "chatbot_documents", ["chatbot_id", "status"])
    op.create_table(
        "training_chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("chatbot_id", sa.String(length=128), nullable=False),
        sa.Column("upload_id", sa.String(length=36), nullable=False),
        sa.Column("source_name", sa.String(length=512), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column("vector_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chatbot_id"], ["chatbots.chatbot_id"]),
        sa.ForeignKeyConstraint(["upload_id"], ["uploads.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("vector_id"),
        sa.UniqueConstraint("chatbot_id", "upload_id", "source_name", "chunk_index", name="uq_training_chunk_source"),
    )
    op.create_index("ix_training_chunks_chatbot_owner", "training_chunks", ["tenant_id", "user_id", "chatbot_id"])


def downgrade() -> None:
    """Drop training tables in foreign-key-safe order."""
    op.drop_index("ix_training_chunks_chatbot_owner", table_name="training_chunks")
    op.drop_table("training_chunks")
    op.drop_index("ix_chatbot_documents_status", table_name="chatbot_documents")
    op.drop_table("chatbot_documents")
    op.drop_table("training_job_documents")
    op.drop_index("ix_training_jobs_owner_created", table_name="training_jobs")
    op.drop_table("training_jobs")
    op.drop_index("ix_chatbots_owner", table_name="chatbots")
    op.drop_table("chatbots")
