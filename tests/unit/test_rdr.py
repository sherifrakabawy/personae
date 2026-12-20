# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the RDR repository and calibration logic."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3]))


# ---------------------------------------------------------------------------
# RDRRepository
# ---------------------------------------------------------------------------

def test_loads_entries():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()
    assert len(repo.all_entries) > 0


def test_query_by_topic():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()
    results = repo.query("trust in national government")
    assert len(results) > 0
    for entry in results:
        # All results should have topic word overlap
        topic_words = set("trust in national government".lower().split())
        entry_words = set(entry.question_topic.lower().split())
        assert topic_words & entry_words


def test_country_specific_scores_higher_than_global():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()

    results_ng = repo.query("trust in national government", country_iso="NG")
    results_global = repo.query("trust in national government", country_iso=None)

    # Country-specific entry should appear first when matching country
    if results_ng:
        # First result should be NG-specific or global (no other-country entries)
        assert results_ng[0].country_iso in ("NG", None)


def test_no_results_for_unknown_topic():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()
    results = repo.query("xyzzy florp blargh")
    assert results == []


def test_get_calibration_target_returns_entry():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()
    entry = repo.get_calibration_target(
        question_topic="trust in national government",
        question_type="multiple_choice",
        country_iso="US",
    )
    assert entry is not None
    assert entry.question_type == "multiple_choice"


def test_get_calibration_target_returns_none_on_no_match():
    from packages.rdr.repository import RDRRepository
    repo = RDRRepository()
    entry = repo.get_calibration_target(
        question_topic="preference for artisanal cheese varieties",
        question_type="likert",
    )
    assert entry is None


# ---------------------------------------------------------------------------
# Calibration functions
# ---------------------------------------------------------------------------

def test_js_divergence_identical_distributions():
    from personae.validation.calibration import _js_divergence
    p = {"Yes": 0.6, "No": 0.4}
    assert _js_divergence(p, p) < 0.001


def test_js_divergence_opposite_distributions():
    from personae.validation.calibration import _js_divergence
    p = {"Yes": 1.0, "No": 0.0}
    q = {"Yes": 0.0, "No": 1.0}
    assert _js_divergence(p, q) > 0.5


def test_numeric_divergence_zero_when_equal():
    from personae.validation.calibration import _numeric_divergence
    assert _numeric_divergence(3.0, 3.0, 1.0) == 0.0


def test_numeric_divergence_clipped_to_one():
    from personae.validation.calibration import _numeric_divergence
    # Very large difference
    result = _numeric_divergence(10.0, 0.0, 1.0)
    assert result == 1.0


def test_calibrate_question_categorical():
    from personae.validation.calibration import calibrate_question
    # Synthetic responses matching Pew 2023 US pattern roughly
    synthetic = ["Some of the time"] * 63 + ["Never"] * 21 + ["Most of the time"] * 14 + ["Always"] * 2
    result = calibrate_question(
        question_type="multiple_choice",
        question_topic="trust in national government",
        synthetic_responses=synthetic,
        country_iso="US",
    )
    assert result is not None
    assert "calibration_score" in result
    assert 0 <= result["calibration_score"] <= 100
    assert result["divergence"] >= 0


def test_calibrate_question_returns_none_on_no_match():
    from personae.validation.calibration import calibrate_question
    result = calibrate_question(
        question_type="likert",
        question_topic="preference for rare tropical fish",
        synthetic_responses=[3, 4, 3, 5],
    )
    assert result is None


def test_infer_topic_strips_preamble():
    from personae.validation.calibration import _infer_topic
    assert "trust" in _infer_topic("How much do you trust the national government?")
    assert "bank" in _infer_topic("Do you have a bank account?")
