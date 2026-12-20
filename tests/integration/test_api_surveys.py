# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /surveys endpoints."""
import pytest


@pytest.mark.asyncio
async def test_create_survey(client):
    payload = {
        "title": "Trust in Institutions Survey",
        "description": "A test survey.",
        "questions": [
            {"type": "likert", "text": "How much do you trust the government?", "order": 0},
        ],
    }
    resp = await client.post("/surveys", json=payload)
    assert resp.status_code == 201
    data = resp.json()
    assert "id" in data
    assert data["title"] == "Trust in Institutions Survey"


@pytest.mark.asyncio
async def test_create_survey_missing_title(client):
    resp = await client.post("/surveys", json={"description": "no title"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_get_survey_not_found(client):
    import uuid
    resp = await client.get(f"/surveys/{uuid.uuid4()}")
    assert resp.status_code == 404
