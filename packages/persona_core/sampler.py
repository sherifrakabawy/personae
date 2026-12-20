# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Census-weighted persona sampling.

Produces reproducible PersonaProfile lists from country presets or
explicit demographic distributions.  No LLM calls — pure sampling.

Usage:
    from packages.persona_core.sampler import sample_personas, apply_engagement_gate

    personas = sample_personas(n=10_000, country="eg", seed=42)
    personas = apply_engagement_gate(personas, seed=42)
"""
from __future__ import annotations
import pathlib
import json
import random
from typing import Optional

from .schema import PersonaProfile

# ── Egypt census weights (default) ───────────────────────────────────────────
# These mirror the distributions in presets/eg.json and the 10K scripts.
# Loaded from the census package if available, otherwise these are used.

_EG_DEFAULTS: dict[str, list] = {
    "age":       ["18-34"] * 38 + ["35-54"] * 36 + ["55+"] * 26,
    "gender":    ["male"] * 50 + ["female"] * 50,
    "residence": ["urban"] * 43 + ["rural"] * 57,
    "education": ["none"] * 20 + ["primary"] * 28 + ["secondary"] * 37 + ["tertiary"] * 15,
    "wealth_tier": ["low"] * 30 + ["lower_middle"] * 40 + ["upper_middle"] * 22 + ["high"] * 8,
}

# Engagement base rates (Facebook Egypt empirical approximations)
REACT_RATE    = 0.40
COMMENT_RATE  = 0.12
SHARE_RATE    = 0.05


def _load_country_preset(country: str) -> Optional[dict]:
    """Load demographic distributions from presets/{country}.json if it exists."""
    preset_path = (
        pathlib.Path(__file__).parents[2] / "presets" / f"{country}.json"
    )
    if preset_path.exists():
        try:
            with open(preset_path) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _distributions_for_country(country: str) -> dict[str, list]:
    """
    Return weighted population lists for each demographic dimension.
    Falls back to Egypt defaults if no preset or census data available.
    """
    preset = _load_country_preset(country)
    if preset:
        dims = preset.get("demographic_dimensions", [])
        result: dict[str, list] = {}
        for dim in dims:
            name = dim.get("name")
            if not name or dim.get("distribution") != "categorical":
                continue
            pool: list = []
            for cat in dim.get("categories", []):
                label  = cat["label"]
                weight = cat.get("weight", 1.0)
                count  = max(1, round(weight * 100))
                pool.extend([label] * count)
            if pool:
                result[name] = pool
        if result:
            return result
    return _EG_DEFAULTS


def sample_personas(
    n: int,
    country: str = "eg",
    seed: int = 42,
) -> list[PersonaProfile]:
    """
    Sample n census-weighted PersonaProfile objects.

    Reproducible: same (n, country, seed) always produces the same list.

    Args:
        n:       Number of personas to sample.
        country: ISO-3166-1 alpha-2 country code.  Drives demographic weights.
        seed:    Base random seed.

    Returns:
        List of PersonaProfile, each with a unique id (0..n-1) and seed.
    """
    rng   = random.Random(seed)
    dists = _distributions_for_country(country)
    personas: list[PersonaProfile] = []

    for i in range(n):
        p = PersonaProfile(
            id          = i,
            seed        = seed + i,
            age         = rng.choice(dists.get("age",       _EG_DEFAULTS["age"])),
            gender      = rng.choice(dists.get("gender",    _EG_DEFAULTS["gender"])),
            residence   = rng.choice(dists.get("residence", _EG_DEFAULTS["residence"])),
            education   = rng.choice(dists.get("education", _EG_DEFAULTS["education"])),
            wealth_tier = rng.choice(dists.get("wealth_tier", _EG_DEFAULTS["wealth_tier"])),
            country     = country,
        )
        personas.append(p)

    return personas


def apply_engagement_gate(
    personas: list[PersonaProfile],
    seed: int = 42,
    react_rate:   float = REACT_RATE,
    comment_rate: float = COMMENT_RATE,
    share_rate:   float = SHARE_RATE,
) -> list[dict]:
    """
    Apply a seeded engagement gate to a list of personas.

    Returns augmented dicts (PersonaProfile.as_dict() + gate fields) so
    downstream code can filter reactors/commenters/sharers without LLM calls.

    Gate fields added:
        will_react:   bool
        will_comment: bool  (only True if will_react is True)
        will_share:   bool  (only True if will_react is True)

    The gate is deterministic: same seed → same engagement decisions.
    """
    rng = random.Random(seed ^ 0xDEAD)
    results: list[dict] = []
    for p in personas:
        d = p.as_dict()
        d["will_react"]   = rng.random() < react_rate
        d["will_comment"] = d["will_react"] and rng.random() < (comment_rate / react_rate)
        d["will_share"]   = d["will_react"] and rng.random() < (share_rate   / react_rate)
        results.append(d)
    return results
