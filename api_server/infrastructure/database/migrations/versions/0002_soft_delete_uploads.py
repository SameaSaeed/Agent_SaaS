"""Add soft-delete timestamp to uploads."""

from alembic import op
import sqlalchemy as sa

revision = "0002_soft_delete_uploads"
down_revision = "0001_uploads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add a nullable deletion timestamp for metadata-only deletion."""
    op.add_column("uploads", sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    """Remove the soft-delete timestamp."""
    op.drop_column("uploads", "deleted_at")
