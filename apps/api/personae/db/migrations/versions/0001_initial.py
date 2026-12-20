"""initial

Revision ID: 0001
Revises:
Create Date: 2026-04-01 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
import sqlmodel

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "survey",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("title", sqlmodel.AutoString(), nullable=False),
        sa.Column("description", sqlmodel.AutoString(), nullable=True),
        sa.Column("pages", sa.JSON(), nullable=True),
        sa.Column("logic", sa.JSON(), nullable=True),
        sa.Column("settings", sa.JSON(), nullable=True),
        sa.Column("status", sqlmodel.AutoString(), nullable=False, server_default="draft"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "cohort",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sqlmodel.AutoString(), nullable=False),
        sa.Column("size", sa.Integer(), nullable=False),
        sa.Column("sampling_strategy", sqlmodel.AutoString(), nullable=False),
        sa.Column("demographic_dimensions", sa.JSON(), nullable=True),
        sa.Column("persona_enrichments", sa.JSON(), nullable=True),
        sa.Column("country_context", sqlmodel.AutoString(), nullable=True),
        sa.Column("custom_pcr", sqlmodel.AutoString(), nullable=True),
        sa.Column("custom_wss", sqlmodel.AutoString(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "question",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("survey_id", sa.Uuid(), nullable=False),
        sa.Column("page_id", sqlmodel.AutoString(), nullable=True),
        sa.Column("type", sqlmodel.AutoString(), nullable=False),
        sa.Column("text", sqlmodel.AutoString(), nullable=False),
        sa.Column("options", sa.JSON(), nullable=True),
        sa.Column("scale", sa.JSON(), nullable=True),
        sa.Column("required", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("persona_hint", sqlmodel.AutoString(), nullable=True),
        sa.Column("order", sa.Integer(), nullable=False, server_default="0"),
        sa.ForeignKeyConstraint(["survey_id"], ["survey.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_question_survey_id", "question", ["survey_id"])
    op.create_table(
        "worldstatesnapshot",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("country_data", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "pcrmodule",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sqlmodel.AutoString(), nullable=False),
        sa.Column("version", sqlmodel.AutoString(), nullable=False),
        sa.Column("source", sqlmodel.AutoString(), nullable=False),
        sa.Column("entries", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "persona",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("cohort_id", sa.Uuid(), nullable=False),
        sa.Column("attributes", sa.JSON(), nullable=False),
        sa.Column("enrichment_text", sqlmodel.AutoString(), nullable=True),
        sa.Column("system_prompt", sqlmodel.AutoString(), nullable=True),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="0"),
        sa.ForeignKeyConstraint(["cohort_id"], ["cohort.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_persona_cohort_id", "persona", ["cohort_id"])
    op.create_table(
        "simulationrun",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("survey_id", sa.Uuid(), nullable=False),
        sa.Column("cohort_id", sa.Uuid(), nullable=False),
        sa.Column("llm_config", sa.JSON(), nullable=False),
        sa.Column("input_mode", sqlmodel.AutoString(), nullable=False, server_default="guided"),
        sa.Column("status", sqlmodel.AutoString(), nullable=False, server_default="queued"),
        sa.Column("progress", sa.JSON(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("cost_estimate_usd", sa.Float(), nullable=True),
        sa.Column("world_state_snapshot_id", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["cohort_id"], ["cohort.id"]),
        sa.ForeignKeyConstraint(["survey_id"], ["survey.id"]),
        sa.ForeignKeyConstraint(["world_state_snapshot_id"], ["worldstatesnapshot.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_simulationrun_survey_id", "simulationrun", ["survey_id"])
    op.create_table(
        "response",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("persona_id", sa.Uuid(), nullable=False),
        sa.Column("question_id", sa.Uuid(), nullable=False),
        sa.Column("raw_llm_output", sqlmodel.AutoString(), nullable=False),
        sa.Column("parsed_value", sa.JSON(), nullable=True),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("parse_status", sqlmodel.AutoString(), nullable=False, server_default="ok"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["persona_id"], ["persona.id"]),
        sa.ForeignKeyConstraint(["question_id"], ["question.id"]),
        sa.ForeignKeyConstraint(["run_id"], ["simulationrun.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_response_run_id", "response", ["run_id"])
    op.create_index("ix_response_persona_id", "response", ["persona_id"])
    op.create_table(
        "validationreport",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("coverage_score", sa.Float(), nullable=True),
        sa.Column("within_agent_consistency", sa.Float(), nullable=True),
        sa.Column("inter_agent_variance", sa.Float(), nullable=True),
        sa.Column("demographic_correlation_checks", sa.JSON(), nullable=True),
        sa.Column("parse_failure_rate", sa.Float(), nullable=True),
        sa.Column("calibration_score", sa.Float(), nullable=True),
        sa.Column("reliability_flag", sqlmodel.AutoString(), nullable=True),
        sa.Column("grounding_provenance", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["simulationrun.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id"),
    )


def downgrade() -> None:
    op.drop_table("validationreport")
    op.drop_table("response")
    op.drop_table("simulationrun")
    op.drop_table("persona")
    op.drop_table("pcrmodule")
    op.drop_table("worldstatesnapshot")
    op.drop_table("question")
    op.drop_table("cohort")
    op.drop_table("survey")
