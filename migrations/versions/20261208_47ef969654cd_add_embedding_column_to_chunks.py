"""add embedding column to chunks

Revision ID: 47ef969654cd
Revises: 0128eb4f5268
Create Date: 2026-12-08 07:37:04.254625

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision: str = "47ef969654cd"
down_revision: str | Sequence[str] | None = "0128eb4f5268"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # "vector" is not a built-in Postgres type: the extension has to be switched on before a
    # column can use it. Alembic cannot know that, so this line is written by hand.
    # sqlite has no extensions and no vector type, so it is skipped there and the column
    # below falls back to text.
    if op.get_bind().dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.add_column(
        "chunks",
        sa.Column("embedding", Vector(384).with_variant(sa.Text(), "sqlite"), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    # The extension is left switched on: other things may be using it by now.
    op.drop_column("chunks", "embedding")
