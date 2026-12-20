# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for PCRRepository."""
import pathlib
import pytest
from personae.grounding.pcr import PCRRepository

DOMAINS_PATH = pathlib.Path(__file__).parents[2] / "packages" / "pcr" / "domains"


def test_query_returns_list():
    repo = PCRRepository(domains_path=DOMAINS_PATH)
    result = repo.query({"gender": "female"})
    assert isinstance(result, list)


def test_query_matches_gender_female():
    repo = PCRRepository(domains_path=DOMAINS_PATH)
    result = repo.query({"gender": "female"})
    assert any(e.get("variable") == "formal_account_ownership" for e in result)


def test_query_no_match():
    repo = PCRRepository(domains_path=DOMAINS_PATH)
    result = repo.query({"gender": "nonbinary_not_in_pcr"})
    assert result == []


def test_r_values_within_bounds():
    repo = PCRRepository(domains_path=DOMAINS_PATH)
    repo._load()
    for entry in repo._entries:
        r = entry.get("r")
        assert r is not None
        assert -1.0 <= r <= 1.0, f"r={r} out of bounds in entry: {entry}"


def test_all_entries_have_required_fields():
    required = ["demographic", "variable", "r", "ci_95", "population", "source"]
    repo = PCRRepository(domains_path=DOMAINS_PATH)
    repo._load()
    for entry in repo._entries:
        for field in required:
            assert field in entry, f"Missing field '{field}' in entry: {entry}"
