# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Social graph builder for synthetic persona networks.

Constructs a directed follow graph over a pool of SocialPersonas using
research-grounded homophily parameters drawn from the country's CulturalRegister.

Design principles
-----------------
- Homophily weights from McPherson, Smith-Lovin & Cook (2001) and
  Wimmer & Lewis (2010): age > education > residence > wealth > religion > gender > sector.
- Network density (avg_following) and clustering strength (follow_homophily)
  from Arab Social Media Report (MBRF/UNDP 2017) + Hofstede collectivism scores.
- Influencer bonus from Katz & Lazarsfeld (1955) opinion leader theory and
  Burt (2004) structural holes (tertiary-educated, high-wealth personas attract
  disproportionate inbound follows).
- Base follow rate 12% before bonuses (Ugander et al. 2011).

Usage
-----
    personas = [...]           # list of SocialPersona objects
    edges = build_graph(personas, country="eg", seed=42)
    # edges: list of (follower_id, following_id, weight) tuples
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from .register import CulturalRegister, load_register

logger = logging.getLogger(__name__)

# ── Homophily attribute weights (McPherson et al. 2001; Wimmer & Lewis 2010) ─

_EXACT_WEIGHTS: dict[str, float] = {
    "age":               0.30,
    "education":         0.25,
    "residence":         0.15,
    "wealth_tier":       0.15,
    "religion":          0.12,   # elevated in MENA vs. Western baseline
    "gender":            0.10,   # stronger in gender-segregated contexts
    "employment_sector": 0.08,
}

_ADJACENT_AGE_BONUS = 0.10   # partial credit for neighbouring age band

# Age bands in order — used for adjacency check
_AGE_BANDS = ["18-34", "35-54", "55+"]

# Influencer inbound bonuses (Katz & Lazarsfeld 1955; Burt 2004)
_INFLUENCER_BONUS: dict[tuple[str, str], float] = {
    ("education", "tertiary"): 0.18,
    ("wealth_tier", "high"):   0.10,
}

_BASE_FOLLOW_RATE = 0.12   # Ugander et al. 2011


# ── Public API ────────────────────────────────────────────────────────────────

@dataclass
class EdgeSpec:
    follower_id: UUID
    following_id: UUID
    weight: float


def build_graph(
    personas: list,
    country: str = "eg",
    seed: Optional[int] = None,
    register: Optional[CulturalRegister] = None,
) -> list[EdgeSpec]:
    """
    Build a directed follow graph over a pool of SocialPersonas.

    Args:
        personas:  List of SocialPersona objects (must have .id + demographic attrs).
        country:   ISO country code — determines density and homophily parameters.
        seed:      RNG seed for reproducibility.
        register:  Pre-loaded CulturalRegister; loaded from country if not provided.

    Returns:
        List of EdgeSpec(follower_id, following_id, weight).
        No self-loops. No duplicate edges.
    """
    if not personas:
        return []

    reg = register or load_register(country)
    rng = random.Random(seed)

    n = len(personas)
    target_following = reg.avg_following
    homophily = reg.follow_homophily

    logger.info(
        "Building social graph: %d personas, avg_following=%d, homophily=%.2f",
        n, target_following, homophily,
    )

    # Pre-compute influencer bonuses per persona (inbound)
    inbound_bonus: dict[UUID, float] = {
        p.id: _influencer_bonus(p) for p in personas
    }

    edges: list[EdgeSpec] = []
    seen: set[tuple[UUID, UUID]] = set()

    for follower in personas:
        # How many to follow: sample around avg_following with ±30% variance
        k = max(1, int(rng.gauss(target_following, target_following * 0.30)))
        k = min(k, n - 1)

        # Score all candidates
        candidates = [p for p in personas if p.id != follower.id]
        scores = [
            _follow_score(follower, candidate, homophily, inbound_bonus[candidate.id])
            for candidate in candidates
        ]

        # Weighted sample without replacement
        chosen = _weighted_sample_no_replace(candidates, scores, k, rng)

        for target in chosen:
            key = (follower.id, target.id)
            if key in seen:
                continue
            seen.add(key)
            w = _follow_score(follower, target, homophily, inbound_bonus[target.id])
            # Normalise weight to 0–1
            w = min(max(w, 0.0), 1.0)
            edges.append(EdgeSpec(follower_id=follower.id, following_id=target.id, weight=w))

    logger.info("Built %d directed edges for %d personas.", len(edges), n)
    return edges


# ── Scoring helpers ───────────────────────────────────────────────────────────

def _follow_score(
    follower,
    candidate,
    homophily: float,
    inbound_bonus: float,
) -> float:
    """
    Compute the unnormalised follow probability for follower → candidate.

    Base rate + homophily-weighted attribute overlap + influencer inbound bonus.
    homophily scales the attribute overlap contribution (0 = random, 1 = fully clustered).
    """
    overlap = _attribute_overlap(follower, candidate)
    score = _BASE_FOLLOW_RATE + homophily * overlap + inbound_bonus
    return max(score, 0.001)   # never exactly zero so sampling stays valid


def _attribute_overlap(a, b) -> float:
    """Sum of weights for matching attributes between two personas."""
    total = 0.0

    for attr, weight in _EXACT_WEIGHTS.items():
        va = getattr(a, attr, None)
        vb = getattr(b, attr, None)
        if va is None or vb is None:
            continue
        if va == vb:
            total += weight

    # Adjacent age band partial credit
    age_a = getattr(a, "age", None)
    age_b = getattr(b, "age", None)
    if age_a and age_b and age_a != age_b:
        try:
            ia, ib = _AGE_BANDS.index(age_a), _AGE_BANDS.index(age_b)
            if abs(ia - ib) == 1:
                total += _ADJACENT_AGE_BONUS
        except ValueError:
            pass

    return total


def _influencer_bonus(persona) -> float:
    """Inbound follow bonus for high-status personas (Katz & Lazarsfeld 1955)."""
    bonus = 0.0
    for (attr, value), b in _INFLUENCER_BONUS.items():
        if getattr(persona, attr, None) == value:
            bonus += b
    return bonus


def _weighted_sample_no_replace(
    items: list,
    weights: list[float],
    k: int,
    rng: random.Random,
) -> list:
    """Weighted sampling without replacement via successive draws."""
    if k >= len(items):
        return list(items)

    pool = list(zip(weights, items))
    chosen = []
    for _ in range(k):
        if not pool:
            break
        ws = [w for w, _ in pool]
        total = sum(ws)
        r = rng.uniform(0, total)
        cumulative = 0.0
        idx = 0
        for i, (w, _) in enumerate(pool):
            cumulative += w
            if cumulative >= r:
                idx = i
                break
        chosen.append(pool[idx][1])
        pool.pop(idx)

    return chosen
