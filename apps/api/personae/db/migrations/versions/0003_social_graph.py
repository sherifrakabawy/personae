"""social graph edges

Revision ID: 0003
Revises: 0002
Create Date: 2026-04-03 00:00:00.000000

Adds:
  - socialedge table  (directed follow graph between SocialPersonas)
"""
from alembic import op
import sqlalchemy as sa
import sqlmodel


revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "socialedge",
        sa.Column("follower_id",  sa.Uuid(), nullable=False),
        sa.Column("following_id", sa.Uuid(), nullable=False),
        sa.Column("weight",       sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("created_at",   sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["follower_id"],  ["socialpersona.id"]),
        sa.ForeignKeyConstraint(["following_id"], ["socialpersona.id"]),
        sa.PrimaryKeyConstraint("follower_id", "following_id"),
    )
    op.create_index("ix_socialedge_follower",  "socialedge", ["follower_id"])
    op.create_index("ix_socialedge_following", "socialedge", ["following_id"])


def downgrade() -> None:
    op.drop_index("ix_socialedge_following", table_name="socialedge")
    op.drop_index("ix_socialedge_follower",  table_name="socialedge")
    op.drop_table("socialedge")
