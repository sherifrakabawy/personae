# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for packages/persona_core/social_graph.py"""
from __future__ import annotations

import sys
import pathlib
import uuid
from dataclasses import dataclass
from typing import Optional
from unittest.mock import patch

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[3]))

from packages.persona_core.social_graph import (
    build_graph,
    _attribute_overlap,
    _influencer_bonus,
    _follow_score,
    EdgeSpec,
)
from packages.persona_core.register import CulturalRegister


# ── Helpers ───────────────────────────────────────────────────────────────────

@dataclass
class FakePersona:
    id: uuid.UUID
    age: str = "18-34"
    gender: str = "male"
    residence: str = "urban"
    education: str = "secondary"
    wealth_tier: str = "lower_middle"
    religion: Optional[str] = None
    employment_sector: Optional[str] = None
    country: str = "eg"


def _make(n: int, **kwargs) -> list[FakePersona]:
    return [FakePersona(id=uuid.uuid4(), **kwargs) for _ in range(n)]


def _identical_pair(**attrs):
    p1 = FakePersona(id=uuid.uuid4(), **attrs)
    p2 = FakePersona(id=uuid.uuid4(), **attrs)
    return p1, p2


def _different_pair():
    p1 = FakePersona(id=uuid.uuid4(), age="18-34", education="none",
                     residence="rural", wealth_tier="low", gender="male")
    p2 = FakePersona(id=uuid.uuid4(), age="55+", education="tertiary",
                     residence="urban", wealth_tier="high", gender="female")
    return p1, p2


def _eg_register() -> CulturalRegister:
    from packages.persona_core.register import load_register
    return load_register("eg")


# ── _attribute_overlap ────────────────────────────────────────────────────────

class TestAttributeOverlap:
    def test_identical_scores_higher_than_different(self):
        p1, p2 = _identical_pair(age="18-34", education="tertiary",
                                  residence="urban", wealth_tier="high")
        p3, p4 = _different_pair()
        assert _attribute_overlap(p1, p2) > _attribute_overlap(p3, p4)

    def test_age_match_contributes(self):
        base = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34"),
            FakePersona(id=uuid.uuid4(), age="55+"),
        )
        with_match = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34"),
            FakePersona(id=uuid.uuid4(), age="18-34"),
        )
        assert with_match > base

    def test_adjacent_age_partial_credit(self):
        # 18-34 and 35-54 are adjacent
        score_adjacent = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34"),
            FakePersona(id=uuid.uuid4(), age="35-54"),
        )
        score_far = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34"),
            FakePersona(id=uuid.uuid4(), age="55+"),
        )
        assert score_adjacent > score_far

    def test_no_age_attribute_skipped(self):
        """Missing attributes should not crash."""
        p1 = FakePersona(id=uuid.uuid4())
        p2 = FakePersona(id=uuid.uuid4())
        # Remove age by setting to None
        p1.age = None
        p2.age = None
        score = _attribute_overlap(p1, p2)
        assert score >= 0.0

    def test_all_matching_higher_than_partial(self):
        full = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34", education="tertiary",
                        residence="urban", wealth_tier="high", gender="male"),
            FakePersona(id=uuid.uuid4(), age="18-34", education="tertiary",
                        residence="urban", wealth_tier="high", gender="male"),
        )
        partial = _attribute_overlap(
            FakePersona(id=uuid.uuid4(), age="18-34", education="none",
                        residence="rural", wealth_tier="low", gender="female"),
            FakePersona(id=uuid.uuid4(), age="18-34", education="tertiary",
                        residence="urban", wealth_tier="high", gender="male"),
        )
        assert full > partial


# ── _influencer_bonus ─────────────────────────────────────────────────────────

class TestInfluencerBonus:
    def test_tertiary_gets_bonus(self):
        p = FakePersona(id=uuid.uuid4(), education="tertiary", wealth_tier="lower_middle")
        assert _influencer_bonus(p) == pytest.approx(0.18)

    def test_high_wealth_gets_bonus(self):
        p = FakePersona(id=uuid.uuid4(), education="secondary", wealth_tier="high")
        assert _influencer_bonus(p) == pytest.approx(0.10)

    def test_both_stacks(self):
        p = FakePersona(id=uuid.uuid4(), education="tertiary", wealth_tier="high")
        assert _influencer_bonus(p) == pytest.approx(0.28)

    def test_no_bonus_for_average_persona(self):
        p = FakePersona(id=uuid.uuid4(), education="secondary", wealth_tier="lower_middle")
        assert _influencer_bonus(p) == pytest.approx(0.0)


# ── _follow_score ─────────────────────────────────────────────────────────────

class TestFollowScore:
    def test_score_always_positive(self):
        p1, p2 = _different_pair()
        assert _follow_score(p1, p2, homophily=0.5, inbound_bonus=0.0) > 0

    def test_high_homophily_amplifies_similar(self):
        p1, p2 = _identical_pair(age="18-34", education="tertiary",
                                   residence="urban", wealth_tier="high")
        score_low  = _follow_score(p1, p2, homophily=0.1, inbound_bonus=0.0)
        score_high = _follow_score(p1, p2, homophily=0.9, inbound_bonus=0.0)
        assert score_high > score_low

    def test_inbound_bonus_adds_to_score(self):
        p1, p2 = _different_pair()
        without = _follow_score(p1, p2, homophily=0.5, inbound_bonus=0.0)
        with_b  = _follow_score(p1, p2, homophily=0.5, inbound_bonus=0.18)
        assert with_b > without


# ── build_graph ───────────────────────────────────────────────────────────────

class TestBuildGraph:
    def test_empty_personas_returns_empty(self):
        assert build_graph([], country="eg") == []

    def test_single_persona_no_edges(self):
        p = FakePersona(id=uuid.uuid4())
        assert build_graph([p], country="eg") == []

    def test_returns_edge_specs(self):
        personas = _make(10, age="18-34", education="secondary")
        edges = build_graph(personas, country="eg", seed=42)
        assert all(isinstance(e, EdgeSpec) for e in edges)

    def test_no_self_loops(self):
        personas = _make(20)
        edges = build_graph(personas, country="eg", seed=42)
        assert all(e.follower_id != e.following_id for e in edges)

    def test_no_duplicate_edges(self):
        personas = _make(20)
        edges = build_graph(personas, country="eg", seed=42)
        pairs = [(e.follower_id, e.following_id) for e in edges]
        assert len(pairs) == len(set(pairs))

    def test_weights_in_range(self):
        personas = _make(20)
        edges = build_graph(personas, country="eg", seed=42)
        assert all(0.0 <= e.weight <= 1.0 for e in edges)

    def test_reproducible_with_seed(self):
        personas = _make(20)
        e1 = build_graph(personas, country="eg", seed=99)
        e2 = build_graph(personas, country="eg", seed=99)
        assert [(e.follower_id, e.following_id) for e in e1] == \
               [(e.follower_id, e.following_id) for e in e2]

    def test_different_seeds_differ(self):
        personas = _make(30)
        e1 = build_graph(personas, country="eg", seed=1)
        e2 = build_graph(personas, country="eg", seed=2)
        pairs1 = set((e.follower_id, e.following_id) for e in e1)
        pairs2 = set((e.follower_id, e.following_id) for e in e2)
        assert pairs1 != pairs2

    def test_egypt_denser_than_default(self):
        """Egypt (avg_following=420) should produce more edges than default (180)."""
        personas = _make(50)
        eg_edges  = build_graph(personas, country="eg",      seed=42)
        def_edges = build_graph(personas, country="default",  seed=42)
        assert len(eg_edges) > len(def_edges)

    def test_homophily_clusters_similar_personas(self):
        """
        High-homophily register should produce proportionally more same-age edges.
        """
        young = _make(15, age="18-34", education="secondary", gender="male",
                      residence="urban", wealth_tier="lower_middle")
        old   = _make(15, age="55+",   education="none",      gender="female",
                      residence="rural", wealth_tier="low")
        personas = young + old

        # High homophily register
        high_reg = CulturalRegister(avg_following=50, follow_homophily=0.95)
        edges_h = build_graph(personas, country="eg", seed=42, register=high_reg)

        # Low homophily register
        low_reg = CulturalRegister(avg_following=50, follow_homophily=0.05)
        edges_l = build_graph(personas, country="eg", seed=42, register=low_reg)

        young_ids = {p.id for p in young}
        old_ids   = {p.id for p in old}

        def same_age_frac(edges):
            same = sum(
                1 for e in edges
                if (e.follower_id in young_ids and e.following_id in young_ids) or
                   (e.follower_id in old_ids   and e.following_id in old_ids)
            )
            return same / len(edges) if edges else 0

        assert same_age_frac(edges_h) > same_age_frac(edges_l)

    def test_influencer_attracts_more_followers(self):
        """Tertiary-educated, high-wealth persona should attract above-average inbound follows."""
        regular   = _make(60, education="secondary", wealth_tier="lower_middle",
                          age="18-34", gender="male", residence="urban")
        influencer = FakePersona(id=uuid.uuid4(), education="tertiary",
                                  wealth_tier="high", age="35-54",
                                  gender="female", residence="rural")
        personas = regular + [influencer]

        # Use a sparse register so the pool isn't saturated (everyone follows everyone)
        sparse_reg = CulturalRegister(avg_following=15, follow_homophily=0.50)
        edges = build_graph(personas, country="eg", seed=42, register=sparse_reg)

        influencer_inbound  = sum(1 for e in edges if e.following_id == influencer.id)
        avg_regular_inbound = sum(
            1 for e in edges if e.following_id in {p.id for p in regular}
        ) / len(regular)

        assert influencer_inbound > avg_regular_inbound

    def test_custom_register_respected(self):
        personas = _make(30)
        tight_reg = CulturalRegister(avg_following=200, follow_homophily=0.9)
        sparse_reg = CulturalRegister(avg_following=5,  follow_homophily=0.1)
        e_tight  = build_graph(personas, country="eg", seed=42, register=tight_reg)
        e_sparse = build_graph(personas, country="eg", seed=42, register=sparse_reg)
        assert len(e_tight) > len(e_sparse)
