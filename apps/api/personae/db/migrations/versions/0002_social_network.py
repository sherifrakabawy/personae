"""social network tables

Revision ID: 0002
Revises: 0001
Create Date: 2026-04-03 00:00:00.000000

Adds:
  - subject column on survey (topic-sentiment subject JSON)
  - topicsentimentsnapshot table
  - topic_sentiment_snapshot_id FK on simulationrun
  - segmentlifeprofile table
  - postreactionjob / postreactionresult tables
  - socialpersona table
  - feedpost table  (+ image_url column)
  - feedreaction table  (+ parent_reaction_id self-FK for reply threads)
"""
from alembic import op
import sqlalchemy as sa
import sqlmodel

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── survey: add subject column ────────────────────────────────────────────
    op.add_column("survey", sa.Column("subject", sa.JSON(), nullable=True))

    # ── topicsentimentsnapshot ────────────────────────────────────────────────
    op.create_table(
        "topicsentimentsnapshot",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("subject_name", sqlmodel.AutoString(), nullable=False),
        sa.Column("subject_type", sqlmodel.AutoString(), nullable=False),
        sa.Column("subject_scope", sa.JSON(), nullable=False),
        sa.Column("country_segments", sa.JSON(), nullable=False),
        sa.Column("raw_signal_counts", sa.JSON(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── simulationrun: add topic_sentiment_snapshot_id FK ────────────────────
    op.add_column(
        "simulationrun",
        sa.Column("topic_sentiment_snapshot_id", sa.Uuid(), nullable=True),
    )
    op.create_foreign_key(
        "fk_simulationrun_topicsentimentsnapshot",
        "simulationrun", "topicsentimentsnapshot",
        ["topic_sentiment_snapshot_id"], ["id"],
    )

    # ── segmentlifeprofile ────────────────────────────────────────────────────
    op.create_table(
        "segmentlifeprofile",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("country_iso", sqlmodel.AutoString(), nullable=False),
        sa.Column("segment_key", sqlmodel.AutoString(), nullable=False),
        sa.Column("segment_description", sqlmodel.AutoString(), nullable=False),
        sa.Column("persona_archetype", sqlmodel.AutoString(), nullable=False),
        sa.Column("narrative_summary", sqlmodel.AutoString(), nullable=False),
        sa.Column("profile_data", sa.JSON(), nullable=False),
        sa.Column("survey_relevant_facts", sa.JSON(), nullable=False),
        sa.Column("llm_model_used", sqlmodel.AutoString(), nullable=False),
        sa.Column("schema_version", sqlmodel.AutoString(), nullable=False, server_default="1.0"),
        sa.Column("generated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_segmentlifeprofile_country_iso", "segmentlifeprofile", ["country_iso"])
    op.create_index("ix_segmentlifeprofile_segment_key",  "segmentlifeprofile", ["segment_key"])

    # ── postreactionjob ───────────────────────────────────────────────────────
    op.create_table(
        "postreactionjob",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("cohort_id", sa.Uuid(), nullable=False),
        sa.Column("post_text", sqlmodel.AutoString(), nullable=False),
        sa.Column("post_image_url", sqlmodel.AutoString(), nullable=True),
        sa.Column("post_image_base64", sqlmodel.AutoString(), nullable=True),
        sa.Column("platform", sqlmodel.AutoString(), nullable=False, server_default="facebook"),
        sa.Column("image_description", sqlmodel.AutoString(), nullable=True),
        sa.Column("llm_config", sa.JSON(), nullable=False),
        sa.Column("status", sqlmodel.AutoString(), nullable=False, server_default="queued"),
        sa.Column("progress", sa.JSON(), nullable=False),
        sa.Column("world_state_snapshot_id", sa.Uuid(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("cost_estimate_usd", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["cohort_id"], ["cohort.id"]),
        sa.ForeignKeyConstraint(["world_state_snapshot_id"], ["worldstatesnapshot.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_postreactionjob_cohort_id", "postreactionjob", ["cohort_id"])

    # ── postreactionresult ────────────────────────────────────────────────────
    op.create_table(
        "postreactionresult",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("persona_id", sa.Uuid(), nullable=False),
        sa.Column("reaction_emoji", sqlmodel.AutoString(), nullable=False),
        sa.Column("would_comment", sa.Boolean(), nullable=False),
        sa.Column("comment_text", sqlmodel.AutoString(), nullable=True),
        sa.Column("would_share", sa.Boolean(), nullable=False),
        sa.Column("private_sentiment", sqlmodel.AutoString(), nullable=False),
        sa.Column("engagement_reason", sqlmodel.AutoString(), nullable=False),
        sa.Column("raw_llm_output", sqlmodel.AutoString(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("parse_status", sqlmodel.AutoString(), nullable=False, server_default="ok"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"],      ["postreactionjob.id"]),
        sa.ForeignKeyConstraint(["persona_id"],  ["persona.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_postreactionresult_job_id",     "postreactionresult", ["job_id"])
    op.create_index("ix_postreactionresult_persona_id", "postreactionresult", ["persona_id"])

    # ── socialpersona ─────────────────────────────────────────────────────────
    op.create_table(
        "socialpersona",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("age", sqlmodel.AutoString(), nullable=False),
        sa.Column("gender", sqlmodel.AutoString(), nullable=False),
        sa.Column("residence", sqlmodel.AutoString(), nullable=False),
        sa.Column("education", sqlmodel.AutoString(), nullable=False),
        sa.Column("wealth_tier", sqlmodel.AutoString(), nullable=False),
        sa.Column("country", sqlmodel.AutoString(), nullable=False, server_default="eg"),
        sa.Column("city", sqlmodel.AutoString(), nullable=True),
        sa.Column("marital_status", sqlmodel.AutoString(), nullable=True),
        sa.Column("occupation", sqlmodel.AutoString(), nullable=True),
        sa.Column("facebook_profile", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_socialpersona_seed", "socialpersona", ["seed"])

    # ── feedpost ──────────────────────────────────────────────────────────────
    op.create_table(
        "feedpost",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("author_persona_id", sa.Uuid(), nullable=True),
        sa.Column("author_label", sqlmodel.AutoString(), nullable=True),
        sa.Column("text", sqlmodel.AutoString(), nullable=False),
        sa.Column("platform", sqlmodel.AutoString(), nullable=False, server_default="facebook"),
        sa.Column("topic_tag", sqlmodel.AutoString(), nullable=True),
        sa.Column("image_url", sqlmodel.AutoString(), nullable=True),
        sa.Column("image_description", sqlmodel.AutoString(), nullable=True),
        sa.Column("reactions_status", sqlmodel.AutoString(), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["author_persona_id"], ["socialpersona.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_feedpost_author_persona_id", "feedpost", ["author_persona_id"])

    # ── feedreaction ──────────────────────────────────────────────────────────
    op.create_table(
        "feedreaction",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("post_id", sa.Uuid(), nullable=False),
        sa.Column("persona_id", sa.Uuid(), nullable=False),
        sa.Column("parent_reaction_id", sa.Uuid(), nullable=True),
        sa.Column("emoji", sqlmodel.AutoString(), nullable=False),
        sa.Column("comment_text", sqlmodel.AutoString(), nullable=True),
        sa.Column("private_sentiment", sqlmodel.AutoString(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["post_id"],            ["feedpost.id"]),
        sa.ForeignKeyConstraint(["persona_id"],         ["socialpersona.id"]),
        sa.ForeignKeyConstraint(["parent_reaction_id"], ["feedreaction.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_feedreaction_post_id",            "feedreaction", ["post_id"])
    op.create_index("ix_feedreaction_persona_id",         "feedreaction", ["persona_id"])
    op.create_index("ix_feedreaction_parent_reaction_id", "feedreaction", ["parent_reaction_id"])


def downgrade() -> None:
    op.drop_index("ix_feedreaction_parent_reaction_id", "feedreaction")
    op.drop_index("ix_feedreaction_persona_id",         "feedreaction")
    op.drop_index("ix_feedreaction_post_id",            "feedreaction")
    op.drop_table("feedreaction")

    op.drop_index("ix_feedpost_author_persona_id", "feedpost")
    op.drop_table("feedpost")

    op.drop_index("ix_socialpersona_seed", "socialpersona")
    op.drop_table("socialpersona")

    op.drop_index("ix_postreactionresult_persona_id", "postreactionresult")
    op.drop_index("ix_postreactionresult_job_id",     "postreactionresult")
    op.drop_table("postreactionresult")

    op.drop_index("ix_postreactionjob_cohort_id", "postreactionjob")
    op.drop_table("postreactionjob")

    op.drop_index("ix_segmentlifeprofile_segment_key",  "segmentlifeprofile")
    op.drop_index("ix_segmentlifeprofile_country_iso", "segmentlifeprofile")
    op.drop_table("segmentlifeprofile")

    op.drop_constraint("fk_simulationrun_topicsentimentsnapshot", "simulationrun", type_="foreignkey")
    op.drop_column("simulationrun", "topic_sentiment_snapshot_id")

    op.drop_table("topicsentimentsnapshot")

    op.drop_column("survey", "subject")
