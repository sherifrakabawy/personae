# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for PromptBuilder."""
import uuid
import pytest
from personae.engine.prompt_builder import PromptBuilder
from personae.db.models import Persona, Survey, Question


def make_persona(attrs=None):
    return Persona(
        id=uuid.uuid4(),
        cohort_id=uuid.uuid4(),
        attributes=attrs or {"age": "35-54", "gender": "female"},
        enrichment_text="A 40 year old female from US.",
        seed=42,
    )


def make_survey():
    return Survey(id=uuid.uuid4(), title="Test Survey", description="A test survey.")


def make_question(qtype="multiple_choice", options=None):
    return Question(
        id=uuid.uuid4(),
        survey_id=uuid.uuid4(),
        type=qtype,
        text="How satisfied are you with public transport?",
        options=options or ["Very satisfied", "Satisfied", "Neutral", "Dissatisfied"],
        order=0,
    )


def test_system_prompt_contains_attributes():
    builder = PromptBuilder()
    system = builder.build_system_prompt(make_persona(), make_survey())
    assert "35-54" in system
    assert "female" in system


def test_system_prompt_contains_enrichment():
    builder = PromptBuilder()
    system = builder.build_system_prompt(make_persona(), make_survey())
    assert "A 40 year old female from US." in system


def test_pcr_entries_in_system_prompt():
    entries = [{"variable": "institutional_trust", "r": 0.45}]
    builder = PromptBuilder(pcr_entries=entries)
    system = builder.build_system_prompt(make_persona(), make_survey())
    # Variable name is rendered as human-readable text (underscores → spaces)
    assert "institutional trust" in system
    assert "notably" in system or "somewhat" in system or "slightly" in system


def test_wss_snapshot_in_system_prompt():
    snapshot = {"US": {"inflation": 2.9, "unemployment": 4.1}}
    persona = make_persona({"age": "35-54", "gender": "female", "country": "US"})
    builder = PromptBuilder(wss_snapshot=snapshot)
    system = builder.build_system_prompt(persona, make_survey())
    assert "inflation" in system


def test_question_prompt_contains_question_text():
    builder = PromptBuilder()
    q = make_question()
    prompt = builder.build_question_prompt(q)
    assert "public transport" in prompt


def test_question_prompt_contains_options():
    builder = PromptBuilder()
    q = make_question(options=["Yes", "No", "Maybe"])
    prompt = builder.build_question_prompt(q)
    assert "Yes" in prompt and "No" in prompt


def test_format_instruction_present():
    builder = PromptBuilder()
    q = make_question(qtype="nps")
    prompt = builder.build_question_prompt(q)
    assert "0 to 10" in prompt


def test_rolling_history_injected():
    builder = PromptBuilder()
    q = make_question()
    history = [{"question_text": "Previous Q", "answer": "Satisfied"}]
    prompt = builder.build_question_prompt(q, answer_history=history)
    assert "Previous Q" in prompt


def test_first_question_includes_survey_context():
    builder = PromptBuilder()
    messages = builder.build_messages(make_persona(), make_survey(), make_question())
    user_msg = messages[1]["content"]
    assert "Test Survey" in user_msg


def test_subsequent_question_no_survey_context():
    builder = PromptBuilder()
    history = [{"question_text": "Q1", "answer": "Neutral"}]
    messages = builder.build_messages(make_persona(), make_survey(), make_question(), answer_history=history)
    user_msg = messages[1]["content"]
    assert "Test Survey" not in user_msg
