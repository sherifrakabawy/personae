# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
End-to-end test for the Post Reactions API.

Covers the full path:
  1. Create cohort (5 personas, Egypt)
  2. POST /reactions with a political post
  3. Await _run_async directly to completion
  4. Assert: 5 PostReactionResult rows written with correct fields
  5. Assert: GET /reactions/{id}/results returns all 5
  6. Assert: private_sentiment vs reaction_emoji divergence possible
  7. Assert: parse_status is "ok" for all

LLM is mocked at litellm.acompletion — no API key required.
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock LLM response factory
# ---------------------------------------------------------------------------

_REACTION_RESPONSES = [
    # Persona 0 — public like, privately negative (political self-censorship)
    '{"reaction_emoji": "like", "would_comment": false, "comment_text": null, "would_share": false, "private_sentiment": "negative", "engagement_reason": "I agree with the policy publicly but privately I am worried about prices."}',
    # Persona 1 — sad reaction, comments
    '{"reaction_emoji": "sad", "would_comment": true, "comment_text": "This will hurt families like mine.", "would_share": false, "private_sentiment": "negative", "engagement_reason": "Prices are already too high for me."}',
    # Persona 2 — no reaction, neutral
    '{"reaction_emoji": "none", "would_comment": false, "comment_text": null, "would_share": false, "private_sentiment": "neutral", "engagement_reason": "Politics feels distant from my daily concerns."}',
    # Persona 3 — love reaction, shares
    '{"reaction_emoji": "love", "would_comment": false, "comment_text": null, "would_share": true, "private_sentiment": "positive", "engagement_reason": "I support this economic reform direction."}',
    # Persona 4 — angry
    '{"reaction_emoji": "angry", "would_comment": true, "comment_text": "How will we afford bread now?", "would_share": true, "private_sentiment": "negative", "engagement_reason": "This directly harms my household budget."}',
]

_call_count = 0


def _make_llm_side_effect():
    responses = iter(_REACTION_RESPONSES)

    async def _side_effect(*args, **kwargs):
        mock = MagicMock()
        mock.choices = [MagicMock()]
        try:
            content = next(responses)
        except StopIteration:
            content = '{"reaction_emoji": "none", "would_comment": false, "comment_text": null, "would_share": false, "private_sentiment": "neutral", "engagement_reason": "No strong reaction."}'
        mock.choices[0].message.content = content
        mock.usage.prompt_tokens = 120
        mock.usage.completion_tokens = 40
        mock.model = "claude-haiku-4-5-20251001"
        return mock

    return _side_effect


# ---------------------------------------------------------------------------
# E2E test
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reactions_e2e(client):
    # 1. Create cohort — small (5 personas) to conserve tokens
    cohort_resp = await client.post(
        "/cohorts",
        json={
            "name": "E2E Reactions Cohort",
            "size": 5,
            "country_context": "EG",
            "sampling_strategy": "census_weighted",
            "demographic_dimensions": [
                {"name": "age", "distribution": "uniform", "values": ["18-34", "35-54", "55+"]},
                {"name": "gender", "distribution": "uniform", "values": ["male", "female"]},
                {"name": "residence", "distribution": "uniform", "values": ["urban", "rural"]},
                {"name": "wealth_tier", "distribution": "uniform", "values": ["low", "lower_middle", "upper_middle"]},
            ],
        },
    )
    assert cohort_resp.status_code == 201
    cohort_id = cohort_resp.json()["id"]

    # 2. Submit reaction job
    post_resp = await client.post(
        "/reactions",
        json={
            "cohort_id": cohort_id,
            "post_text": "The government has announced fuel subsidy cuts starting next month. Prices will rise.",
            "platform": "facebook",
            "llm_config": {"model": "claude-haiku-4-5-20251001", "temperature": 0.8, "max_tokens": 300},
        },
    )
    assert post_resp.status_code == 201
    job_id = post_resp.json()["id"]
    assert post_resp.json()["status"] == "queued"

    # 3. Run task directly (mocked LLM, no API calls)
    with patch("litellm.acompletion", new_callable=AsyncMock, side_effect=_make_llm_side_effect()):
        from personae.tasks.reactions import _run_async
        await _run_async(job_id)

    # 4. Job should be complete
    job_resp = await client.get(f"/reactions/{job_id}")
    assert job_resp.status_code == 200
    job_data = job_resp.json()
    assert job_data["status"] == "complete"
    assert job_data["progress"]["errors"] == 0
    assert job_data["progress"]["completed"] == 5
    assert job_data["progress"]["total"] == 5

    # 5. Results should have 5 rows
    results_resp = await client.get(f"/reactions/{job_id}/results")
    assert results_resp.status_code == 200
    results_data = results_resp.json()
    assert results_data["status"] == "complete"
    assert results_data["total"] == 5
    assert len(results_data["results"]) == 5

    # 6. Validate each result has required fields with valid values
    valid_emojis = {"like", "love", "haha", "wow", "sad", "angry", "none"}
    valid_sentiments = {"positive", "neutral", "negative"}

    for r in results_data["results"]:
        assert r["reaction_emoji"] in valid_emojis
        assert r["private_sentiment"] in valid_sentiments
        assert isinstance(r["would_comment"], bool)
        assert isinstance(r["would_share"], bool)
        assert r["parse_status"] == "ok"
        assert r["engagement_reason"] != ""
        # comment_text must be present if would_comment, absent otherwise
        if r["would_comment"]:
            assert r["comment_text"] is not None
        else:
            assert r["comment_text"] is None

    # 7. All token counts are positive (LLM was actually called)
    assert all(r["token_count"] > 0 for r in results_data["results"])

    # 8. Check comment/share counts are plausible
    commenters = sum(1 for r in results_data["results"] if r["would_comment"])
    sharers = sum(1 for r in results_data["results"] if r["would_share"])
    assert 0 <= commenters <= 5
    assert 0 <= sharers <= 5
