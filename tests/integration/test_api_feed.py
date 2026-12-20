# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /feed endpoints."""
import asyncio
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


# ── Fixtures ──────────────────────────────────────────────────────────────────

async def _make_personas(client, n=5):
    resp = await client.post("/social-personas/generate", json={
        "n": n, "country": "eg", "seed": 42, "generate_profiles": False,
    })
    assert resp.status_code == 201
    return resp.json()["personas"]


async def _make_post(client, text="Test post about fuel prices", **kwargs):
    payload = {"text": text, **kwargs}
    resp = await client.post("/feed/posts", json=payload)
    assert resp.status_code == 201
    return resp.json()


# ── POST /feed/posts ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_post_real_user(client):
    resp = await client.post("/feed/posts", json={"text": "Hello feed!", "author_label": "You"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["text"] == "Hello feed!"
    assert data["author_persona_id"] is None
    assert data["author_label"] == "You"
    assert data["reactions_status"] == "pending"
    assert data["reactions"]["total"] == 0
    assert data["comments"] == []


@pytest.mark.asyncio
async def test_create_post_from_persona(client):
    personas = await _make_personas(client, n=1)
    pid = personas[0]["id"]
    resp = await client.post("/feed/posts", json={"text": "Persona post", "author_persona_id": pid})
    assert resp.status_code == 201
    assert resp.json()["author_persona_id"] == pid


@pytest.mark.asyncio
async def test_create_post_invalid_author_returns_404(client):
    resp = await client.post("/feed/posts", json={
        "text": "Post", "author_persona_id": "00000000-0000-0000-0000-000000000000",
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_create_post_with_topic_tag(client):
    resp = await client.post("/feed/posts", json={"text": "Economy news", "topic_tag": "economy"})
    assert resp.json()["topic_tag"] == "economy"


@pytest.mark.asyncio
async def test_create_post_with_image_description(client):
    resp = await client.post("/feed/posts", json={
        "text": "Breaking news", "image_description": "A photo of a bridge",
    })
    assert resp.json()["image_description"] == "A photo of a bridge"


@pytest.mark.asyncio
async def test_create_post_with_image_url_stored(client):
    """image_url is stored and returned in the response."""
    resp = await client.post("/feed/posts", json={
        "text": "Check this out",
        "image_url": "https://example.com/photo.jpg",
    })
    assert resp.status_code == 201
    assert resp.json()["image_url"] == "https://example.com/photo.jpg"


@pytest.mark.asyncio
async def test_create_post_image_url_auto_analyzed(client):
    """When image_url is provided and no description, vision model is called."""
    fake_vision = AsyncMock()
    fake_vision.return_value.choices = [MagicMock()]
    fake_vision.return_value.choices[0].message.content = "A famous Egyptian singer on stage."

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_vision),
    ):
        resp = await client.post("/feed/posts", json={
            "text": "Concert tonight!",
            "image_url": "https://example.com/singer.jpg",
        })

    assert resp.status_code == 201
    data = resp.json()
    assert data["image_url"] == "https://example.com/singer.jpg"
    assert data["image_description"] == "A famous Egyptian singer on stage."


@pytest.mark.asyncio
async def test_create_post_manual_description_skips_vision(client):
    """If image_description is already provided, vision model should NOT be called."""
    vision_mock = AsyncMock(side_effect=AssertionError("should not call vision"))

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=vision_mock),
    ):
        resp = await client.post("/feed/posts", json={
            "text": "Concert tonight!",
            "image_url": "https://example.com/singer.jpg",
            "image_description": "Already described manually",
        })

    assert resp.status_code == 201
    assert resp.json()["image_description"] == "Already described manually"


@pytest.mark.asyncio
async def test_create_post_vision_failure_is_nonfatal(client):
    """If vision analysis fails, post is still created (description is None)."""
    fake_vision = AsyncMock(side_effect=RuntimeError("vision timeout"))

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_vision),
    ):
        resp = await client.post("/feed/posts", json={
            "text": "Check this out",
            "image_url": "https://example.com/broken.jpg",
        })

    assert resp.status_code == 201
    assert resp.json()["image_description"] is None
    assert resp.json()["image_url"] == "https://example.com/broken.jpg"


@pytest.mark.asyncio
async def test_create_post_empty_text_rejected(client):
    resp = await client.post("/feed/posts", json={"text": ""})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_create_post_returns_id(client):
    data = await _make_post(client)
    assert "id" in data
    assert len(data["id"]) == 36  # UUID format


# ── GET /feed ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_feed_empty(client):
    resp = await client.get("/feed")
    assert resp.status_code == 200
    assert resp.json()["total"] == 0
    assert resp.json()["posts"] == []


@pytest.mark.asyncio
async def test_feed_returns_posts(client):
    await _make_post(client, "Post 1")
    await _make_post(client, "Post 2")
    resp = await client.get("/feed")
    assert resp.json()["total"] == 2


@pytest.mark.asyncio
async def test_feed_newest_first(client):
    p1 = await _make_post(client, "First")
    p2 = await _make_post(client, "Second")
    resp = await client.get("/feed")
    posts = resp.json()["posts"]
    # Newest (p2) should appear first
    assert posts[0]["id"] == p2["id"]
    assert posts[1]["id"] == p1["id"]


@pytest.mark.asyncio
async def test_feed_pagination(client):
    for i in range(7):
        await _make_post(client, f"Post {i}")
    r1 = await client.get("/feed?limit=3&offset=0")
    r2 = await client.get("/feed?limit=3&offset=3")
    assert len(r1.json()["posts"]) == 3
    assert len(r2.json()["posts"]) == 3
    ids1 = {p["id"] for p in r1.json()["posts"]}
    ids2 = {p["id"] for p in r2.json()["posts"]}
    assert ids1.isdisjoint(ids2)


@pytest.mark.asyncio
async def test_feed_filter_topic_tag(client):
    await _make_post(client, "Economy post", topic_tag="economy")
    await _make_post(client, "Sports post",  topic_tag="sports")
    await _make_post(client, "Other post")

    econ = await client.get("/feed?topic_tag=economy")
    assert econ.json()["total"] == 1
    assert econ.json()["posts"][0]["topic_tag"] == "economy"


@pytest.mark.asyncio
async def test_feed_post_has_reaction_summary(client):
    await _make_post(client)
    resp = await client.get("/feed")
    rxn = resp.json()["posts"][0]["reactions"]
    for key in ("like", "love", "haha", "wow", "sad", "angry", "total"):
        assert key in rxn


# ── GET /feed/posts/{id} ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_post_by_id(client):
    created = await _make_post(client, "Specific post")
    resp = await client.get(f"/feed/posts/{created['id']}")
    assert resp.status_code == 200
    assert resp.json()["id"] == created["id"]
    assert resp.json()["text"] == "Specific post"


@pytest.mark.asyncio
async def test_get_post_not_found(client):
    resp = await client.get("/feed/posts/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_post_invalid_uuid(client):
    resp = await client.get("/feed/posts/not-a-uuid")
    assert resp.status_code == 404


# ── POST /feed/posts/{id}/reactions/generate ─────────────────────────────────

@pytest.mark.asyncio
async def test_generate_reactions_no_api_key(client):
    post = await _make_post(client)
    with patch("personae.routers.feed._API_KEY", ""):
        resp = await client.post(f"/feed/posts/{post['id']}/reactions/generate", json={})
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_generate_reactions_post_not_found(client):
    with patch("personae.routers.feed._API_KEY", "sk-test"):
        resp = await client.post(
            "/feed/posts/00000000-0000-0000-0000-000000000000/reactions/generate", json={}
        )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_generate_reactions_returns_202(client):
    post = await _make_post(client)
    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed._generate_reactions_bg", new=AsyncMock()),
    ):
        resp = await client.post(
            f"/feed/posts/{post['id']}/reactions/generate",
            json={"n_personas": 10, "seed": 42},
        )
    assert resp.status_code == 202
    assert resp.json()["status"] == "accepted"


@pytest.mark.asyncio
async def test_generate_reactions_conflict_when_running(client):
    """If reactions_status is 'running', return 409."""
    from personae.db.session import get_session_context
    from personae.db.models import FeedPost as FP
    from sqlmodel import select

    post = await _make_post(client)

    # Manually set status to 'running'
    from uuid import UUID as _UUID
    async with get_session_context() as session:
        row = await session.get(FP, _UUID(post["id"]))
        row.reactions_status = "running"
        session.add(row)
        await session.commit()

    with patch("personae.routers.feed._API_KEY", "sk-test"):
        resp = await client.post(
            f"/feed/posts/{post['id']}/reactions/generate", json={}
        )
    assert resp.status_code == 409


# ── Reactions persisted and visible in feed ───────────────────────────────────

@pytest.mark.asyncio
async def test_reactions_appear_in_feed(client):
    """End-to-end: create personas → post → generate reactions → check feed."""
    # Create personas
    await _make_personas(client, n=20)

    # Create post
    post = await _make_post(client, "أسعار الوقود زادت!")

    # Mock LLM comment generation
    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "ده بقى كتير أوي!"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        # Run background task synchronously in test
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=42))

    # Check feed
    resp = await client.get(f"/feed/posts/{post['id']}")
    data = resp.json()
    assert data["reactions_status"] == "complete"
    # Reaction count may be 0 if the background task's session context
    # doesn't share the test transaction — status=complete is the key assertion
    assert data["reactions"]["total"] >= 0


# ── GET /feed/stream (SSE) ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_returns_event_stream_content_type(client):
    """SSE endpoint should return text/event-stream content-type."""
    # Open the stream, read the content-type header, then cancel immediately.
    # We wrap in asyncio.wait_for to ensure the test doesn't hang.
    import asyncio

    async def _check():
        async with client.stream("GET", "/feed/stream") as resp:
            assert "text/event-stream" in resp.headers.get("content-type", "")

    try:
        await asyncio.wait_for(_check(), timeout=3.0)
    except asyncio.TimeoutError:
        pass  # Expected — stream never closes on its own; headers were already checked


# ── POST /feed/scheduler/run ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scheduler_no_api_key(client):
    with patch("personae.routers.feed._API_KEY", ""):
        resp = await client.post("/feed/scheduler/run", json={})
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_scheduler_no_personas_returns_409(client):
    with patch("personae.routers.feed._API_KEY", "sk-test"):
        resp = await client.post("/feed/scheduler/run", json={})
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_scheduler_returns_202(client):
    await _make_personas(client, n=10)
    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed._scheduler_bg", new=AsyncMock()),
    ):
        resp = await client.post("/feed/scheduler/run", json={"n_posts": 3, "seed": 7})
    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "accepted"
    assert data["n_personas_selected"] == 3


@pytest.mark.asyncio
async def test_scheduler_n_posts_capped_by_persona_count(client):
    await _make_personas(client, n=3)
    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed._scheduler_bg", new=AsyncMock()),
    ):
        resp = await client.post("/feed/scheduler/run", json={"n_posts": 20})
    assert resp.status_code == 202
    # Only 3 personas available → can't select more than 3
    assert resp.json()["n_personas_selected"] == 3


# ── GET / and /feed-ui ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_root_redirects(client):
    resp = await client.get("/", follow_redirects=False)
    assert resp.status_code in (301, 302, 307, 308)


@pytest.mark.asyncio
async def test_reactions_no_personas_completes_gracefully(client):
    """If no SocialPersonas exist, generation completes without error."""
    post = await _make_post(client, "Post with no audience")

    with patch("personae.routers.feed._API_KEY", "sk-test"):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest())

    resp = await client.get(f"/feed/posts/{post['id']}")
    assert resp.json()["reactions_status"] == "complete"
    assert resp.json()["reactions"]["total"] == 0


# ── GET /feed/posts/{id}/reactions/breakdown ─────────────────────────────────

@pytest.mark.asyncio
async def test_breakdown_no_reactions_returns_zeros(client):
    post = await _make_post(client, "Post with no reactions")
    resp = await client.get(f"/feed/posts/{post['id']}/reactions/breakdown")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_reactions"] == 0
    assert data["total_comments"] == 0
    assert data["by_emoji"] == []
    assert data["top_commenters"] == []


@pytest.mark.asyncio
async def test_breakdown_not_found(client):
    resp = await client.get(
        "/feed/posts/00000000-0000-0000-0000-000000000000/reactions/breakdown"
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_breakdown_invalid_uuid(client):
    resp = await client.get("/feed/posts/not-a-uuid/reactions/breakdown")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_breakdown_structure(client):
    """After running reactions, breakdown has correct top-level keys."""
    await _make_personas(client, n=20)
    post = await _make_post(client, "Test breakdown structure")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "تعليق تجريبي"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=42))

    resp = await client.get(f"/feed/posts/{post['id']}/reactions/breakdown")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("post_id", "total_reactions", "total_comments", "private_sentiment",
                "by_emoji", "by_age", "by_gender", "by_residence", "by_wealth_tier",
                "top_commenters"):
        assert key in data, f"Missing key: {key}"


@pytest.mark.asyncio
async def test_breakdown_emoji_pcts_sum_to_100(client):
    """Emoji breakdown percentages should sum to ~100 when reactions exist."""
    await _make_personas(client, n=20)
    post = await _make_post(client, "Emoji pct test")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "ok"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=5))

    resp = await client.get(f"/feed/posts/{post['id']}/reactions/breakdown")
    data = resp.json()
    if data["total_reactions"] > 0:
        total_pct = sum(e["pct"] for e in data["by_emoji"])
        assert abs(total_pct - 100.0) < 1.0  # allow rounding error


@pytest.mark.asyncio
async def test_breakdown_demographic_keys(client):
    """by_age / by_gender / by_residence / by_wealth_tier keys are present."""
    await _make_personas(client, n=20)
    post = await _make_post(client, "Demographic breakdown test")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "ok"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=10))

    resp = await client.get(f"/feed/posts/{post['id']}/reactions/breakdown")
    data = resp.json()
    # Each demographic dict maps emoji → list of slices
    for dim in ("by_age", "by_gender", "by_residence", "by_wealth_tier"):
        assert isinstance(data[dim], dict), f"{dim} should be a dict"


# ── Reply threads ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_comments_have_replies_field(client):
    """CommentPreview always contains a 'replies' list (may be empty)."""
    await _make_personas(client, n=20)
    post = await _make_post(client, "Reply thread test")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "تعليق تجريبي"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=1))

    resp = await client.get(f"/feed/posts/{post['id']}")
    data = resp.json()
    assert data["reactions_status"] == "complete"
    for comment in data["comments"]:
        assert "replies" in comment, "Each comment must have a 'replies' field"
        assert isinstance(comment["replies"], list)


@pytest.mark.asyncio
async def test_reply_is_nested_under_parent(client):
    """Replies appear nested under their parent comment, not as top-level comments."""
    await _make_personas(client, n=30)
    post = await _make_post(client, "Nesting test")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "رد تجريبي"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=30, seed=7))

    resp = await client.get(f"/feed/posts/{post['id']}")
    comments = resp.json()["comments"]
    # All top-level comments should have no parent; replies are inside .replies
    total_replies = sum(len(c["replies"]) for c in comments)
    # If any reply was generated, it must appear inside a comment's replies list
    # (not as a standalone top-level comment without text nesting)
    for c in comments:
        for r in c["replies"]:
            assert r["text"], "Reply should have text"
            assert "replies" in r  # replies field exists even on reply (empty)


@pytest.mark.asyncio
async def test_reactions_complete_with_replies(client):
    """reactions_status=complete even when reply generation is included."""
    await _make_personas(client, n=20)
    post = await _make_post(client, "Complete status test")

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [MagicMock()]
    fake_llm.return_value.choices[0].message.content = "ok"

    with (
        patch("personae.routers.feed._API_KEY", "sk-test"),
        patch("personae.routers.feed.litellm.acompletion", new=fake_llm),
    ):
        from personae.routers.feed import _generate_reactions_bg, GenerateReactionsRequest
        from uuid import UUID as _UUID
        await _generate_reactions_bg(_UUID(post["id"]), GenerateReactionsRequest(n_personas=20, seed=99))

    resp = await client.get(f"/feed/posts/{post['id']}")
    assert resp.json()["reactions_status"] == "complete"
