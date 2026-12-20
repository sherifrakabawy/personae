# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Social distance and reply-stance logic.

Used by:
    - reactions service  (inter-persona reply threads)
    - social network     (interaction probabilities)

All functions operate on plain dicts (as returned by apply_engagement_gate /
PersonaProfile.as_dict()) so they work in both the scripts and future services.
"""
from __future__ import annotations
import random

_WEALTH_ORDER = ["low", "lower_middle", "upper_middle", "high"]
_AGE_ORDER    = ["18-34", "35-54", "55+"]
_EDU_ORDER    = ["none", "primary", "secondary", "tertiary"]


def social_distance(p1: dict, p2: dict) -> float:
    """
    Composite social distance between two persona dicts (0 = identical profile).

    Weights:
        wealth_tier  × 2.0  (dominant economic divide)
        age band     × 1.0
        education    × 0.5
        residence    × 0.5  (urban/rural)
        gender       × 0.25
    """
    w = abs(_WEALTH_ORDER.index(p1["wealth_tier"]) - _WEALTH_ORDER.index(p2["wealth_tier"]))
    a = abs(_AGE_ORDER.index(p1["age"])            - _AGE_ORDER.index(p2["age"]))
    e = abs(_EDU_ORDER.index(p1["education"])      - _EDU_ORDER.index(p2["education"]))
    r = 0 if p1["residence"] == p2["residence"] else 1
    g = 0 if p1["gender"]    == p2["gender"]    else 0.5
    return w * 2.0 + a * 1.0 + e * 0.5 + r * 0.5 + g * 0.25


def reply_stance(distance: float, rng: random.Random) -> str:
    """
    Choose a reply stance given the social distance between two personas.

    Returns one of: "agree" | "amplify" | "nuance" | "challenge"

    Close profiles (distance ≤ 1) lean toward agreement/amplification.
    Moderate distance (1–3) leans toward nuance.
    High distance (> 3) introduces more challenge.

    Note: "challenge" in an Egyptian social media context means subtle
    framing pushback, NOT overt defence of a politically unsafe position.
    """
    if distance <= 1.0:
        return rng.choices(["agree", "amplify", "nuance"],   weights=[50, 30, 20])[0]
    elif distance <= 3.0:
        return rng.choices(["agree", "nuance", "challenge"], weights=[40, 45, 15])[0]
    else:
        return rng.choices(["agree", "nuance", "challenge"], weights=[25, 45, 30])[0]
