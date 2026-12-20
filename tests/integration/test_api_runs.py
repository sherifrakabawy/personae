# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for /runs endpoints."""
import uuid
import pytest


@pytest.mark.asyncio
async def test_create_run(client):
    # Create survey and cohort first
    survey_resp = await client.post(
        "/surveys",
        json={"title": "Test Survey", "questions": [{"type": "likert", "text": "Q1", "order": 0}]},
    )
    assert survey_resp.status_code == 201
    survey_id = survey_resp.json()["id"]

    cohort_resp = await client.post(
        "/cohorts",
        json={
            "name": "Test Cohort",
            "size": 5,
            "demographic_dimensions": [
                {"name": "age", "distribution": "uniform", "min": 18, "max": 65}
            ],
        },
    )
    assert cohort_resp.status_code == 201
    cohort_id = cohort_resp.json()["id"]

    # The Celery task dispatch fails gracefully when Redis isn't running in tests
    run_resp = await client.post(
        "/runs",
        json={
            "survey_id": survey_id,
            "cohort_id": cohort_id,
            "llm_config": {"model": "gpt-4o-mini", "temperature": 0.7, "max_tokens": 256},
        },
    )
    assert run_resp.status_code == 201
    data = run_resp.json()
    assert "id" in data
    assert data["status"] == "queued"


@pytest.mark.asyncio
async def test_get_run_not_found(client):
    resp = await client.get(f"/runs/{uuid.uuid4()}")
    assert resp.status_code == 404
