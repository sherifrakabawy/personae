# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /social-personas endpoints."""
import dataclasses
import pytest
from unittest.mock import AsyncMock, patch

from packages.persona_core.schema import FacebookProfile

_FAKE_FP = FacebookProfile(
    full_name_ar="نور محمد", full_name_en="Nour Mohamed",
    username="nour.m", join_year="2015", bio="بحب الحياة",
    avatar_color="#1877f2", cover_gradient=["#1877f2", "#42b72a"],
    about={"work": "seamstress"}, life_events=[], recent_posts=[],
    liked_pages=[], groups=[], friends_sample=[],
    backstory="Nour is a young woman.", speech_style="Colloquial.", recent_life="Busy.",
)
_FAKE_FP_DICT = dataclasses.asdict(_FAKE_FP)


def _gen_payload(**kwargs):
    base = {"n": 5, "country": "eg", "seed": 42, "generate_profiles": False}
    base.update(kwargs)
    return base


# ── POST /social-personas/generate ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_generate_without_profiles(client):
    resp = await client.post("/social-personas/generate", json=_gen_payload())
    assert resp.status_code == 201
    data = resp.json()
    assert data["created"] == 5
    assert data["skipped"] == 0
    assert len(data["personas"]) == 5


@pytest.mark.asyncio
async def test_generate_persona_fields(client):
    resp = await client.post("/social-personas/generate", json=_gen_payload(n=1))
    p = resp.json()["personas"][0]
    for field in ("id", "seed", "age", "gender", "residence", "education", "wealth_tier", "country"):
        assert field in p
    assert p["country"] == "eg"
    assert p["has_profile"] is False
    assert p["facebook_profile"] is None


@pytest.mark.asyncio
async def test_generate_valid_demographic_values(client):
    resp = await client.post("/social-personas/generate", json=_gen_payload(n=20))
    for p in resp.json()["personas"]:
        assert p["age"]         in ("18-34", "35-54", "55+")
        assert p["gender"]      in ("male", "female")
        assert p["residence"]   in ("urban", "rural")
        assert p["education"]   in ("none", "primary", "secondary", "tertiary")
        assert p["wealth_tier"] in ("low", "lower_middle", "upper_middle", "high")


@pytest.mark.asyncio
async def test_generate_skips_duplicates(client):
    # First call creates 5
    r1 = await client.post("/social-personas/generate", json=_gen_payload(n=5, seed=42))
    assert r1.json()["created"] == 5

    # Same seed → all 5 already exist
    r2 = await client.post("/social-personas/generate", json=_gen_payload(n=5, seed=42))
    assert r2.json()["created"] == 0
    assert r2.json()["skipped"] == 5


@pytest.mark.asyncio
async def test_generate_partial_overlap(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=3, seed=42))
    # seed=42 produces ids 0-4 → seeds 42-46; now ask for 5 starting at same seed
    r2 = await client.post("/social-personas/generate", json=_gen_payload(n=5, seed=42))
    assert r2.json()["created"] == 2   # only seeds 44+3=45,46 are new... actually seeds 42,43,44 exist; 45,46 new
    assert r2.json()["skipped"] == 3


@pytest.mark.asyncio
async def test_generate_with_profiles_no_api_key(client):
    with patch("personae.routers.social_personas._API_KEY", ""):
        resp = await client.post("/social-personas/generate", json=_gen_payload(generate_profiles=True))
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_generate_with_profiles_stores_profile(client):
    with (
        patch("personae.routers.social_personas._API_KEY", "sk-test"),
        patch(
            "personae.routers.social_personas.generate_facebook_profile",
            new=AsyncMock(return_value=_FAKE_FP),
        ),
    ):
        resp = await client.post("/social-personas/generate", json=_gen_payload(
            n=2, seed=100, generate_profiles=True,
        ))
    assert resp.status_code == 201
    data = resp.json()
    assert data["created"] == 2
    for p in data["personas"]:
        assert p["has_profile"] is True
        assert p["facebook_profile"]["full_name_ar"] == "نور محمد"


@pytest.mark.asyncio
async def test_generate_profile_failure_is_non_fatal(client):
    """If one profile generation fails the others should still be saved."""
    call_count = 0

    async def _flaky(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("timeout")
        return _FAKE_FP

    with (
        patch("personae.routers.social_personas._API_KEY", "sk-test"),
        patch("personae.routers.social_personas.generate_facebook_profile", new=_flaky),
    ):
        resp = await client.post("/social-personas/generate", json=_gen_payload(
            n=3, seed=200, generate_profiles=True,
        ))

    assert resp.status_code == 201
    data = resp.json()
    assert data["created"] == 3
    profiles = [p["has_profile"] for p in data["personas"]]
    # first failed, next two succeeded
    assert profiles.count(True) == 2
    assert profiles.count(False) == 1


@pytest.mark.asyncio
async def test_generate_n_too_large_rejected(client):
    resp = await client.post("/social-personas/generate", json=_gen_payload(n=2000))
    assert resp.status_code == 422


# ── GET /social-personas ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_list_empty(client):
    resp = await client.get("/social-personas")
    assert resp.status_code == 200
    assert resp.json()["total"] == 0
    assert resp.json()["personas"] == []


@pytest.mark.asyncio
async def test_list_after_generate(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=8))
    resp = await client.get("/social-personas")
    assert resp.json()["total"] == 8


@pytest.mark.asyncio
async def test_list_pagination(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=10))
    r1 = await client.get("/social-personas?limit=3&offset=0")
    r2 = await client.get("/social-personas?limit=3&offset=3")
    assert len(r1.json()["personas"]) == 3
    assert len(r2.json()["personas"]) == 3
    ids1 = {p["id"] for p in r1.json()["personas"]}
    ids2 = {p["id"] for p in r2.json()["personas"]}
    assert ids1.isdisjoint(ids2)


@pytest.mark.asyncio
async def test_list_filter_country(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=5, country="eg"))
    resp = await client.get("/social-personas?country=eg")
    assert resp.json()["total"] == 5
    resp2 = await client.get("/social-personas?country=ma")
    assert resp2.json()["total"] == 0


@pytest.mark.asyncio
async def test_list_filter_gender(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=50))
    males   = (await client.get("/social-personas?gender=male&limit=500")).json()["total"]
    females = (await client.get("/social-personas?gender=female&limit=500")).json()["total"]
    assert males + females == 50


@pytest.mark.asyncio
async def test_list_filter_has_profile_false(client):
    await client.post("/social-personas/generate", json=_gen_payload(n=3, generate_profiles=False))
    resp = await client.get("/social-personas?has_profile=false")
    assert resp.json()["total"] == 3


@pytest.mark.asyncio
async def test_list_filter_has_profile_true(client):
    # No profiles yet → 0
    await client.post("/social-personas/generate", json=_gen_payload(n=3))
    resp = await client.get("/social-personas?has_profile=true")
    assert resp.json()["total"] == 0


# ── GET /social-personas/{id} ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_persona_by_id(client):
    create_resp = await client.post("/social-personas/generate", json=_gen_payload(n=1))
    created_id  = create_resp.json()["personas"][0]["id"]

    resp = await client.get(f"/social-personas/{created_id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == created_id


@pytest.mark.asyncio
async def test_get_persona_not_found(client):
    resp = await client.get("/social-personas/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_persona_invalid_uuid(client):
    resp = await client.get("/social-personas/not-a-uuid")
    assert resp.status_code == 404


# ── DELETE /social-personas/{id} ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delete_persona(client):
    create_resp = await client.post("/social-personas/generate", json=_gen_payload(n=1, seed=999))
    pid = create_resp.json()["personas"][0]["id"]

    del_resp = await client.delete(f"/social-personas/{pid}")
    assert del_resp.status_code == 204

    get_resp = await client.get(f"/social-personas/{pid}")
    assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_nonexistent_returns_404(client):
    resp = await client.delete("/social-personas/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404
