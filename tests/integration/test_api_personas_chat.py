# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /personas and /chat endpoints."""
import dataclasses
import pytest
from unittest.mock import AsyncMock, patch

from packages.persona_core.schema import FacebookProfile


# ── Helpers ───────────────────────────────────────────────────────────────────

_PERSONA_SPEC = {
    "age":         "18-34",
    "gender":      "female",
    "residence":   "urban",
    "education":   "secondary",
    "wealth_tier": "lower_middle",
    "country":     "eg",
    "seed":        42,
}

_FAKE_PROFILE = {
    "full_name_ar":   "نور محمد",
    "full_name_en":   "Nour Mohamed",
    "username":       "nour.m",
    "join_year":      "2015",
    "bio":            "بحب الحياة",
    "avatar_color":   "#1877f2",
    "cover_gradient": ["#1877f2", "#42b72a"],
    "about":          {"work": "seamstress", "current_city": "Cairo"},
    "life_events":    [],
    "recent_posts":   [],
    "liked_pages":    [],
    "groups":         [],
    "friends_sample": [],
    "backstory":      "Nour is a young woman from Ain Shams.",
    "speech_style":   "Writes in colloquial Egyptian Arabic.",
    "recent_life":    "Thinking about work.",
}


# ── POST /personas/sample ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_sample_returns_list(client):
    resp = await client.post("/personas/sample", json={"n": 10, "country": "eg", "seed": 42})
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 10


@pytest.mark.asyncio
async def test_sample_persona_fields(client):
    resp = await client.post("/personas/sample", json={"n": 1, "seed": 42})
    assert resp.status_code == 200
    p = resp.json()[0]
    for field in ("id", "age", "gender", "residence", "education", "wealth_tier", "country"):
        assert field in p, f"Missing field: {field}"


@pytest.mark.asyncio
async def test_sample_valid_demographic_values(client):
    resp = await client.post("/personas/sample", json={"n": 50, "seed": 7})
    assert resp.status_code == 200
    for p in resp.json():
        assert p["age"]         in ("18-34", "35-54", "55+")
        assert p["gender"]      in ("male", "female")
        assert p["residence"]   in ("urban", "rural")
        assert p["education"]   in ("none", "primary", "secondary", "tertiary")
        assert p["wealth_tier"] in ("low", "lower_middle", "upper_middle", "high")


@pytest.mark.asyncio
async def test_sample_reproducible(client):
    r1 = await client.post("/personas/sample", json={"n": 20, "seed": 99})
    r2 = await client.post("/personas/sample", json={"n": 20, "seed": 99})
    assert r1.json() == r2.json()


@pytest.mark.asyncio
async def test_sample_different_seeds_differ(client):
    r1 = await client.post("/personas/sample", json={"n": 20, "seed": 1})
    r2 = await client.post("/personas/sample", json={"n": 20, "seed": 2})
    assert r1.json() != r2.json()


@pytest.mark.asyncio
async def test_sample_with_gate(client):
    resp = await client.post("/personas/sample", json={"n": 20, "seed": 42, "apply_gate": True})
    assert resp.status_code == 200
    for p in resp.json():
        assert "will_react"   in p
        assert "will_comment" in p
        assert "will_share"   in p


@pytest.mark.asyncio
async def test_sample_gate_constraint(client):
    """will_comment and will_share can only be True when will_react is True."""
    resp = await client.post("/personas/sample", json={"n": 200, "seed": 42, "apply_gate": True})
    for p in resp.json():
        if p["will_comment"]:
            assert p["will_react"]
        if p["will_share"]:
            assert p["will_react"]


@pytest.mark.asyncio
async def test_sample_n_too_large_rejected(client):
    resp = await client.post("/personas/sample", json={"n": 200_000})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_sample_n_zero_rejected(client):
    resp = await client.post("/personas/sample", json={"n": 0})
    assert resp.status_code == 422


# ── POST /personas/profile ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_profile_no_api_key_returns_503(client):
    """When no API key is configured the endpoint should return 503."""
    with patch("personae.routers.personas._API_KEY", ""):
        resp = await client.post("/personas/profile", json=_PERSONA_SPEC)
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_profile_returns_facebook_profile_shape(client):
    from packages.persona_core.schema import FacebookProfile
    import dataclasses

    fake_fp = FacebookProfile(**{f.name: _FAKE_PROFILE.get(f.name, f.default)
                                  for f in dataclasses.fields(FacebookProfile)})

    with (
        patch("personae.routers.personas._API_KEY", "sk-test"),
        patch(
            "personae.routers.personas.generate_facebook_profile",
            new=AsyncMock(return_value=fake_fp),
        ),
    ):
        resp = await client.post("/personas/profile", json=_PERSONA_SPEC)

    assert resp.status_code == 200
    data = resp.json()
    assert data["full_name_ar"] == "نور محمد"
    assert data["full_name_en"] == "Nour Mohamed"
    assert "about" in data
    assert "recent_posts" in data


@pytest.mark.asyncio
async def test_profile_llm_error_returns_500(client):
    with (
        patch("personae.routers.personas._API_KEY", "sk-test"),
        patch(
            "personae.routers.personas.generate_facebook_profile",
            new=AsyncMock(side_effect=RuntimeError("LLM unavailable")),
        ),
    ):
        resp = await client.post("/personas/profile", json=_PERSONA_SPEC)
    assert resp.status_code == 500


# ── POST /chat/message ────────────────────────────────────────────────────────

def _chat_payload(**kwargs):
    base = {
        **_PERSONA_SPEC,
        "message": "أهلاً! كيف حالك؟",
        "history": [],
    }
    base.update(kwargs)
    return base


@pytest.mark.asyncio
async def test_chat_no_api_key_returns_503(client):
    with patch("personae.routers.chat._API_KEY", ""):
        resp = await client.post("/chat/message", json=_chat_payload())
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_chat_returns_reply(client):
    from packages.persona_core.schema import FacebookProfile
    import dataclasses

    fake_fp = FacebookProfile(**{f.name: _FAKE_PROFILE.get(f.name, f.default)
                                  for f in dataclasses.fields(FacebookProfile)})

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "الحمد لله، كويس!"

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile", new=AsyncMock(return_value=fake_fp)),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post("/chat/message", json=_chat_payload())

    assert resp.status_code == 200
    data = resp.json()
    assert data["reply"] == "الحمد لله، كويس!"
    assert data["persona_name_ar"] == "نور محمد"
    assert data["persona_name_en"] == "Nour Mohamed"


@pytest.mark.asyncio
async def test_chat_history_updated(client):
    from packages.persona_core.schema import FacebookProfile
    import dataclasses

    fake_fp = FacebookProfile(**{f.name: _FAKE_PROFILE.get(f.name, f.default)
                                  for f in dataclasses.fields(FacebookProfile)})

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "تمام!"

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile", new=AsyncMock(return_value=fake_fp)),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post("/chat/message", json=_chat_payload(
            message="مرحبا",
            history=[{"role": "user", "content": "سلام"}, {"role": "assistant", "content": "أهلاً"}],
        ))

    data = resp.json()
    history = data["updated_history"]
    # existing 2 + new user + new assistant = 4
    assert len(history) == 4
    assert history[-2]["role"] == "user"
    assert history[-2]["content"] == "مرحبا"
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"] == "تمام!"


@pytest.mark.asyncio
async def test_chat_profile_failure_falls_back(client):
    """If profile generation fails, chat should still work with basic persona."""
    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "مرحبا"

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile",
              new=AsyncMock(side_effect=RuntimeError("profile unavailable"))),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post("/chat/message", json=_chat_payload())

    assert resp.status_code == 200
    assert resp.json()["reply"] == "مرحبا"
    # No profile → names are empty strings
    assert resp.json()["persona_name_ar"] == ""


@pytest.mark.asyncio
async def test_chat_llm_error_returns_500(client):
    from packages.persona_core.schema import FacebookProfile
    import dataclasses

    fake_fp = FacebookProfile(**{f.name: _FAKE_PROFILE.get(f.name, f.default)
                                  for f in dataclasses.fields(FacebookProfile)})

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile", new=AsyncMock(return_value=fake_fp)),
        patch("personae.routers.chat.litellm.acompletion",
              new=AsyncMock(side_effect=RuntimeError("timeout"))),
    ):
        resp = await client.post("/chat/message", json=_chat_payload())

    assert resp.status_code == 500


@pytest.mark.asyncio
async def test_chat_missing_message_rejected(client):
    payload = {**_PERSONA_SPEC, "history": []}  # no "message"
    resp = await client.post("/chat/message", json=payload)
    assert resp.status_code == 422


# ── POST /chat/persona/{id}/message ──────────────────────────────────────────

async def _create_social_persona(client, with_profile=False) -> str:
    """Helper: persist one SocialPersona and return its UUID."""
    if with_profile:
        fp = FacebookProfile(**{f.name: _FAKE_PROFILE.get(f.name, f.default)
                                 for f in dataclasses.fields(FacebookProfile)})
        with (
            patch("personae.routers.social_personas._API_KEY", "sk-test"),
            patch("personae.routers.social_personas.generate_facebook_profile",
                  new=AsyncMock(return_value=fp)),
        ):
            resp = await client.post("/social-personas/generate", json={
                "n": 1, "seed": 77, "generate_profiles": True,
            })
    else:
        resp = await client.post("/social-personas/generate", json={
            "n": 1, "seed": 77, "generate_profiles": False,
        })
    assert resp.status_code == 201
    return resp.json()["personas"][0]["id"]


@pytest.mark.asyncio
async def test_persona_chat_no_api_key(client):
    pid = await _create_social_persona(client)
    with patch("personae.routers.chat._API_KEY", ""):
        resp = await client.post(f"/chat/persona/{pid}/message",
                                  json={"message": "مرحبا"})
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_persona_chat_not_found(client):
    with patch("personae.routers.chat._API_KEY", "sk-test"):
        resp = await client.post(
            "/chat/persona/00000000-0000-0000-0000-000000000000/message",
            json={"message": "مرحبا"},
        )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_persona_chat_invalid_uuid(client):
    with patch("personae.routers.chat._API_KEY", "sk-test"):
        resp = await client.post("/chat/persona/not-a-uuid/message",
                                  json={"message": "مرحبا"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_persona_chat_returns_reply(client):
    pid = await _create_social_persona(client)

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "أهلاً بيك!"

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile",
              new=AsyncMock(side_effect=RuntimeError("skip profile"))),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post(f"/chat/persona/{pid}/message",
                                  json={"message": "كيف حالك؟", "history": []})

    assert resp.status_code == 200
    data = resp.json()
    assert data["reply"] == "أهلاً بيك!"
    assert len(data["updated_history"]) == 2


@pytest.mark.asyncio
async def test_persona_chat_uses_stored_profile(client):
    """If persona has a stored facebook_profile, it should not call generate_facebook_profile."""
    pid = await _create_social_persona(client, with_profile=True)

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "الحمد لله"

    gen_mock = AsyncMock(side_effect=AssertionError("should not call generate"))

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile", new=gen_mock),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post(f"/chat/persona/{pid}/message",
                                  json={"message": "مرحبا"})

    assert resp.status_code == 200
    assert resp.json()["persona_name_ar"] == "نور محمد"


@pytest.mark.asyncio
async def test_persona_chat_history_accumulates(client):
    pid = await _create_social_persona(client)

    fake_llm = AsyncMock()
    fake_llm.return_value.choices = [AsyncMock()]
    fake_llm.return_value.choices[0].message.content = "تمام"

    prior_history = [
        {"role": "user",      "content": "سلام"},
        {"role": "assistant", "content": "أهلاً"},
    ]

    with (
        patch("personae.routers.chat._API_KEY", "sk-test"),
        patch("personae.routers.chat.generate_facebook_profile",
              new=AsyncMock(side_effect=RuntimeError("skip"))),
        patch("personae.routers.chat.litellm.acompletion", new=fake_llm),
    ):
        resp = await client.post(f"/chat/persona/{pid}/message", json={
            "message": "عامل إيه؟",
            "history": prior_history,
        })

    data = resp.json()
    assert len(data["updated_history"]) == 4  # 2 prior + user + assistant
