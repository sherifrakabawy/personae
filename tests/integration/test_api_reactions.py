# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /reactions endpoints."""
import uuid
import pytest


async def _make_cohort(client):
    resp = await client.post(
        "/cohorts",
        json={
            "name": "Reaction Test Cohort",
            "size": 5,
            "country_context": "EG",
            "demographic_dimensions": [
                {"name": "age", "distribution": "uniform", "min": 18, "max": 65}
            ],
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# POST /reactions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_reaction_job_minimal(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={
            "cohort_id": cohort_id,
            "post_text": "The government has announced fuel subsidy cuts starting next month.",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "id" in data
    assert data["status"] == "queued"
    assert data["platform"] == "facebook"
    assert data["post_text"] == "The government has announced fuel subsidy cuts starting next month."
    assert data["image_description"] is None


@pytest.mark.asyncio
async def test_create_reaction_job_all_platforms(client):
    cohort_id = await _make_cohort(client)
    for platform in ("facebook", "twitter", "instagram", "news_article"):
        resp = await client.post(
            "/reactions",
            json={"cohort_id": cohort_id, "post_text": "Test post.", "platform": platform},
        )
        assert resp.status_code == 201, f"Failed for platform {platform}"
        assert resp.json()["platform"] == platform


@pytest.mark.asyncio
async def test_create_reaction_job_invalid_platform(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={"cohort_id": cohort_id, "post_text": "Test.", "platform": "tiktok"},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_reaction_job_both_images_rejected(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={
            "cohort_id": cohort_id,
            "post_text": "Look at this.",
            "post_image_url": "https://example.com/img.jpg",
            "post_image_base64": "abc123",
        },
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_reaction_job_empty_post_text(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={"cohort_id": cohort_id, "post_text": ""},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_reaction_job_missing_cohort(client):
    resp = await client.post(
        "/reactions",
        json={"cohort_id": str(uuid.uuid4()), "post_text": "Some post."},
    )
    # cohort doesn't exist — job is created (queued), task will fail when it runs
    # The API itself doesn't validate FK existence at create time (same as /runs)
    assert resp.status_code == 201


@pytest.mark.asyncio
async def test_create_reaction_job_with_image_url(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={
            "cohort_id": cohort_id,
            "post_text": "Check out this photo.",
            "post_image_url": "https://example.com/photo.jpg",
            "platform": "instagram",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "queued"


@pytest.mark.asyncio
async def test_create_reaction_job_custom_llm_config(client):
    cohort_id = await _make_cohort(client)
    resp = await client.post(
        "/reactions",
        json={
            "cohort_id": cohort_id,
            "post_text": "Test post.",
            "llm_config": {"model": "claude-haiku-4-5-20251001", "temperature": 0.5, "max_tokens": 300},
        },
    )
    assert resp.status_code == 201


# ---------------------------------------------------------------------------
# GET /reactions/{job_id}
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_reaction_job(client):
    cohort_id = await _make_cohort(client)
    create_resp = await client.post(
        "/reactions",
        json={"cohort_id": cohort_id, "post_text": "Hello Egypt."},
    )
    job_id = create_resp.json()["id"]

    resp = await client.get(f"/reactions/{job_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == job_id
    assert data["status"] == "queued"
    assert data["progress"] == {"completed": 0, "total": 0, "errors": 0}


@pytest.mark.asyncio
async def test_get_reaction_job_not_found(client):
    resp = await client.get(f"/reactions/{uuid.uuid4()}")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_reaction_job_invalid_uuid(client):
    resp = await client.get("/reactions/not-a-uuid")
    assert resp.status_code in (404, 422)


# ---------------------------------------------------------------------------
# GET /reactions/{job_id}/results
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_results_empty_while_queued(client):
    cohort_id = await _make_cohort(client)
    create_resp = await client.post(
        "/reactions",
        json={"cohort_id": cohort_id, "post_text": "Prices are rising again."},
    )
    job_id = create_resp.json()["id"]

    resp = await client.get(f"/reactions/{job_id}/results")
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_id"] == job_id
    assert data["status"] == "queued"
    assert data["total"] == 0
    assert data["results"] == []


@pytest.mark.asyncio
async def test_get_results_not_found(client):
    resp = await client.get(f"/reactions/{uuid.uuid4()}/results")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# _parse_reaction unit tests (no API, no LLM)
# ---------------------------------------------------------------------------

def test_parse_reaction_valid():
    from personae.tasks.reactions import _parse_reaction
    raw = '{"reaction_emoji": "sad", "would_comment": true, "comment_text": "This is very bad news.", "would_share": false, "private_sentiment": "negative", "engagement_reason": "Prices affect me directly."}'
    result = _parse_reaction(raw)
    assert result["reaction_emoji"] == "sad"
    assert result["would_comment"] is True
    assert result["comment_text"] == "This is very bad news."
    assert result["would_share"] is False
    assert result["private_sentiment"] == "negative"
    assert result["parse_status"] == "ok"


def test_parse_reaction_emoji_normalisation():
    from personae.tasks.reactions import _parse_reaction
    raw = '{"reaction_emoji": "heart", "would_comment": false, "comment_text": null, "would_share": true, "private_sentiment": "positive", "engagement_reason": "I agree."}'
    result = _parse_reaction(raw)
    assert result["reaction_emoji"] == "love"
    assert result["parse_status"] == "ok"


def test_parse_reaction_markdown_fenced():
    from personae.tasks.reactions import _parse_reaction
    raw = '```json\n{"reaction_emoji": "angry", "would_comment": false, "comment_text": null, "would_share": false, "private_sentiment": "negative", "engagement_reason": "Angry about this."}\n```'
    result = _parse_reaction(raw)
    assert result["reaction_emoji"] == "angry"
    assert result["parse_status"] == "ok"


def test_parse_reaction_invalid_emoji_falls_back_to_none():
    from personae.tasks.reactions import _parse_reaction
    raw = '{"reaction_emoji": "clap", "would_comment": false, "comment_text": null, "would_share": false, "private_sentiment": "positive", "engagement_reason": "Good."}'
    result = _parse_reaction(raw)
    assert result["reaction_emoji"] == "none"
    assert result["parse_status"] == "fallback"


def test_parse_reaction_no_comment_text_when_would_comment_false():
    from personae.tasks.reactions import _parse_reaction
    raw = '{"reaction_emoji": "like", "would_comment": false, "comment_text": "I wanted to say something", "would_share": false, "private_sentiment": "positive", "engagement_reason": "Liked it."}'
    result = _parse_reaction(raw)
    assert result["comment_text"] is None


def test_parse_reaction_string_booleans():
    from personae.tasks.reactions import _parse_reaction
    raw = '{"reaction_emoji": "wow", "would_comment": "true", "comment_text": "Amazing!", "would_share": "false", "private_sentiment": "positive", "engagement_reason": "Surprising news."}'
    result = _parse_reaction(raw)
    assert result["would_comment"] is True
    assert result["would_share"] is False


def test_parse_reaction_invalid_json_returns_failed():
    from personae.tasks.reactions import _parse_reaction
    result = _parse_reaction("This is not JSON at all.")
    assert result["parse_status"] == "failed"
    assert result["reaction_emoji"] == "none"


def test_parse_reaction_truncates_long_fields():
    from personae.tasks.reactions import _parse_reaction
    long_comment = "x" * 600
    long_reason = "y" * 300
    raw = f'{{"reaction_emoji": "like", "would_comment": true, "comment_text": "{long_comment}", "would_share": false, "private_sentiment": "positive", "engagement_reason": "{long_reason}"}}'
    result = _parse_reaction(raw)
    assert len(result["comment_text"]) == 500
    assert len(result["engagement_reason"]) == 200
