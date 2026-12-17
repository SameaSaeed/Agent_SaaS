"""Create tenant-scoped upload metadata table."""

from alembic import op
import sqlalchemy as sa

revision = "0001_uploads"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the uploads table and its tenant query indexes."""
    op.create_table(
        "uploads",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("source_type", sa.String(length=16), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("content_type", sa.String(length=255), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("storage_provider", sa.String(length=32), nullable=False),
        sa.Column("storage_key", sa.String(length=768), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("etag", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("storage_key"),
    )
    op.create_index("ix_uploads_tenant_status", "uploads", ["tenant_id", "status"])
    op.create_index("ix_uploads_tenant_created", "uploads", ["tenant_id", "created_at"])


def downgrade() -> None:
    """Drop the upload table and indexes."""
    op.drop_index("ix_uploads_tenant_created", table_name="uploads")
    op.drop_index("ix_uploads_tenant_status", table_name="uploads")
    op.drop_table("uploads")
