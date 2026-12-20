# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for CohortSampler."""
import uuid
import pytest
from personae.engine.sampler import CohortSampler
from personae.db.models import Cohort

AGE_GENDER_DIMS = [
    {
        "name": "age",
        "distribution": "categorical",
        "categories": [
            {"label": "18-34", "weight": 0.4},
            {"label": "35-54", "weight": 0.35},
            {"label": "55+", "weight": 0.25},
        ],
    },
    {
        "name": "gender",
        "distribution": "categorical",
        "categories": [
            {"label": "female", "weight": 0.51},
            {"label": "male", "weight": 0.49},
        ],
    },
]


def make_cohort(size=5):
    return Cohort(
        id=uuid.uuid4(),
        name="Test Cohort",
        size=size,
        sampling_strategy="census_weighted",
        demographic_dimensions=AGE_GENDER_DIMS,
        country_context="US",
    )


def test_returns_correct_count():
    personas = CohortSampler(make_cohort(size=10), base_seed=42).sample()
    assert len(personas) == 10


def test_attributes_present():
    personas = CohortSampler(make_cohort(size=5), base_seed=42).sample()
    for p in personas:
        assert "age" in p.attributes
        assert "gender" in p.attributes


def test_reproducible():
    cohort = make_cohort(size=5)
    attrs1 = [p.attributes for p in CohortSampler(cohort, base_seed=99).sample()]
    attrs2 = [p.attributes for p in CohortSampler(cohort, base_seed=99).sample()]
    assert attrs1 == attrs2


def test_different_seeds_differ():
    cohort = make_cohort(size=5)
    attrs1 = [p.attributes for p in CohortSampler(cohort, base_seed=1).sample()]
    attrs2 = [p.attributes for p in CohortSampler(cohort, base_seed=2).sample()]
    assert attrs1 != attrs2


def test_persona_seeds_sequential():
    personas = CohortSampler(make_cohort(size=3), base_seed=42).sample()
    assert [p.seed for p in personas] == [42, 43, 44]


def test_age_within_categories():
    personas = CohortSampler(make_cohort(size=50), base_seed=7).sample()
    valid_ages = {"18-34", "35-54", "55+"}
    for p in personas:
        assert p.attributes["age"] in valid_ages


def test_enrichment_text_set():
    personas = CohortSampler(make_cohort(size=3), base_seed=42).sample()
    for p in personas:
        assert p.enrichment_text
        assert "A " in p.enrichment_text
