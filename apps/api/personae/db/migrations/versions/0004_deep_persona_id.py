"""add deep_persona_id to socialpersona

Revision ID: 0004
Revises: 0003
Create Date: 2026-04-05

Adds:
  - socialpersona.deep_persona_id  (nullable text — UUID of DeepPersona file)
  - socialpersona.deep_persona_name (nullable text — display name from deep file)
"""
from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("socialpersona", sa.Column("deep_persona_id",   sa.Text(), nullable=True))
    op.add_column("socialpersona", sa.Column("deep_persona_name", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("socialpersona", "deep_persona_name")
    op.drop_column("socialpersona", "deep_persona_id")
