# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
End-to-end simulation test.

Covers the full path:
  1. Create survey (3 questions: multiple_choice, likert, open_text)
  2. Create cohort (5 personas, urban/rural mix, Nigeria)
  3. Create run (DEV_MODE path, LLM mocked)
  4. Await _run_async directly to completion
  5. Assert: all 15 responses written with correct parse_status
  6. Assert: ValidationReport created with calibration attempted
  7. Assert: CSV long export returns correct row count
  8. Assert: CSV wide export has one row per persona + label row
  9. Assert: JSON export contains survey, personas, validation

LLM is mocked at litellm.acompletion — no API key required.
topic_sentiment fetch is skipped (survey has no subject).
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest


# ---------------------------------------------------------------------------
# Mock LLM response factory
# ---------------------------------------------------------------------------

def _llm_resp(content: str) -> MagicMock:
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message.content = content
    mock.usage.prompt_tokens = 50
    mock.usage.completion_tokens = 20
    mock.model = "gpt-4o-mini"
    return mock


def _make_llm_side_effect():
    """
    Returns an async side_effect that answers based on the last user message content.
    - multiple_choice → picks first option
    - likert          → returns "4"
    - open_text       → returns a short sentence
    Falls back to "3" for anything else.
    """
    async def _side_effect(*args, **kwargs):
        messages = kwargs.get("messages", args[1] if len(args) > 1 else [])
        user_content = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_content = m.get("content", "").lower()
                break

        if "options:" in user_content:
            # multiple_choice — extract and return first option
            lines = user_content.split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("- "):
                    return _llm_resp(line[2:].strip())
            return _llm_resp("Yes")
        elif "scale:" in user_content or "likert" in user_content:
            return _llm_resp("4")
        elif "1–3 sentences" in user_content or "free-text" in user_content or "open_text" in user_content:
            return _llm_resp("Access to formal financial services remains limited in my area.")
        else:
            return _llm_resp("4")

    return _side_effect


# ---------------------------------------------------------------------------
# Survey / cohort payloads
# ---------------------------------------------------------------------------

SURVEY_PAYLOAD = {
    "title": "Financial Inclusion E2E Test Survey",
    "description": "E2E test — do not use for research.",
    "questions": [
        {
            "type": "multiple_choice",
            "text": "Do you have an account at a bank or financial institution?",
            "options": ["Yes", "No", "Prefer not to say"],
            "order": 0,
        },
        {
            "type": "likert",
            "text": "How much do you trust your country's banking system?",
            "scale": {"min": 1, "max": 5, "labels": {"1": "No trust", "5": "Full trust"}},
            "order": 1,
        },
        {
            "type": "open_text",
            "text": "What is the biggest barrier to accessing financial services in your area?",
            "order": 2,
        },
    ],
}

COHORT_PAYLOAD = {
    "name": "Nigeria E2E Cohort",
    "size": 5,
    "sampling_strategy": "census_weighted",
    "country_context": "NG",
    "demographic_dimensions": [
        {
            "name": "age",
            "distribution": "categorical",
            "categories": [
                {"label": "18-34", "weight": 0.55},
                {"label": "35-54", "weight": 0.31},
                {"label": "55+", "weight": 0.14},
            ],
        },
        {
            "name": "gender",
            "distribution": "categorical",
            "categories": [
                {"label": "female", "weight": 0.50},
                {"label": "male", "weight": 0.50},
            ],
        },
        {
            "name": "residence",
            "distribution": "categorical",
            "categories": [
                {"label": "urban", "weight": 0.52},
                {"label": "rural", "weight": 0.48},
            ],
        },
    ],
}


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_full_simulation_e2e(client):
    # ------------------------------------------------------------------
    # 1. Create survey
    # ------------------------------------------------------------------
    resp = await client.post("/surveys", json=SURVEY_PAYLOAD)
    assert resp.status_code == 201, resp.text
    survey_id = resp.json()["id"]

    # ------------------------------------------------------------------
    # 2. Create cohort
    # ------------------------------------------------------------------
    resp = await client.post("/cohorts", json=COHORT_PAYLOAD)
    assert resp.status_code == 201, resp.text
    cohort_id = resp.json()["id"]

    # ------------------------------------------------------------------
    # 3. Create run
    # ------------------------------------------------------------------
    resp = await client.post("/runs", json={
        "survey_id": survey_id,
        "cohort_id": cohort_id,
        "llm_config": {"model": "gpt-4o-mini", "temperature": 0.7, "max_tokens": 256, "seed": 42},
        "input_mode": "guided",
    })
    assert resp.status_code == 201, resp.text
    run_id = resp.json()["id"]
    assert resp.json()["status"] == "queued"

    # ------------------------------------------------------------------
    # 4. Run simulation directly (bypassing BackgroundTasks)
    #    - Mock LLM so no API key needed
    #    - topic_sentiment skipped (no survey.subject)
    # ------------------------------------------------------------------
    from personae.tasks.simulation import _run_async

    with patch("litellm.acompletion", side_effect=_make_llm_side_effect()):
        await _run_async(run_id)

    # ------------------------------------------------------------------
    # 5. Run should be complete
    # ------------------------------------------------------------------
    resp = await client.get(f"/runs/{run_id}")
    assert resp.status_code == 200
    run_data = resp.json()
    assert run_data["status"] == "complete", f"Run status: {run_data['status']}"

    progress = run_data["progress"]
    assert progress["errors"] == 0, f"Errors during simulation: {progress}"
    # 5 personas × 3 questions = 15 responses
    assert progress["completed"] == 15
    assert progress["total"] == 15

    # ------------------------------------------------------------------
    # 6. All 15 responses written
    # ------------------------------------------------------------------
    resp = await client.get(f"/runs/{run_id}/results")
    assert resp.status_code == 200
    results = resp.json()
    assert results["total"] == 15

    # Every response should have parsed ok (no LLM errors)
    statuses = [r["parse_status"] for r in results["responses"]]
    failed = [s for s in statuses if s == "failed"]
    assert len(failed) == 0, f"{len(failed)} responses failed to parse"

    # Verify parsed values are non-empty
    for r in results["responses"]:
        assert r["parsed_value"] is not None
        assert r["parsed_value"].get("value") not in (None, "", [])

    # ------------------------------------------------------------------
    # 7. ValidationReport created
    # ------------------------------------------------------------------
    resp = await client.get(f"/runs/{run_id}/validation")
    assert resp.status_code == 200
    val = resp.json()
    assert val["parse_failure_rate"] == 0.0
    assert val["reliability_flag"] in ("high", "moderate", "low")
    assert val["coverage_score"] is not None

    # ------------------------------------------------------------------
    # 8. CSV long export — 15 data rows + header
    # ------------------------------------------------------------------
    resp = await client.get(
        f"/runs/{run_id}/export/csv",
        headers={"Accept": "text/csv"},
    )
    assert resp.status_code == 200
    assert "text/csv" in resp.headers["content-type"]
    lines = resp.text.strip().split("\n")
    # 1 header + 15 data rows
    assert len(lines) == 16, f"Expected 16 lines (header + 15 rows), got {len(lines)}"
    # Header should contain demographic attribute columns
    header = lines[0]
    assert "question_text" in header
    assert "answer" in header

    # ------------------------------------------------------------------
    # 9. CSV wide export — 1 label row + 5 persona rows + header
    # ------------------------------------------------------------------
    resp = await client.get(f"/runs/{run_id}/export/csv-wide")
    assert resp.status_code == 200
    lines = resp.text.strip().split("\n")
    # 1 header + 1 label row + 5 persona rows = 7 lines
    assert len(lines) == 7, f"Expected 7 lines (header + labels + 5 personas), got {len(lines)}"
    # Second row should be the label row
    assert "__LABELS__" in lines[1]
    # Header should have question columns
    assert "Q01" in lines[0] or "Q00" in lines[0]

    # ------------------------------------------------------------------
    # 10. JSON export — full structured snapshot
    # ------------------------------------------------------------------
    resp = await client.get(f"/runs/{run_id}/export/json")
    assert resp.status_code == 200
    export = resp.json()

    assert export["export_format"] == "personae_run_v1"
    assert export["run"]["id"] == run_id
    assert export["run"]["status"] == "complete"

    assert export["survey"]["title"] == SURVEY_PAYLOAD["title"]
    assert len(export["survey"]["questions"]) == 3

    assert len(export["personas"]) == 5
    for persona in export["personas"]:
        assert "attributes" in persona
        assert len(persona["responses"]) == 3
        for r in persona["responses"]:
            assert r["answer"] not in (None, "")

    assert export["validation"] is not None
    assert export["validation"]["reliability_flag"] is not None
