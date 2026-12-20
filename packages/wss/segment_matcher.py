# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
SegmentMatcher: resolves a persona's demographic attributes to the closest
available SegmentSentiment entry in a WorldStateSnapshot.

Matching strategy (in order):
1. Exact key match: "urban_18_34"
2. Residence + age band fuzzy: "urban_35_54" if "urban_35plus" exists
3. Residence only: "urban_all" or first urban segment
4. Country-level fallback: first available segment
5. None: no sentiment data available
"""

import logging
from typing import Optional

from packages.wss.fetchers.llm_synthesis import (
    infer_segment_from_attributes,
    build_segment_key,
    _normalise_age_band,
)

logger = logging.getLogger(__name__)


def match_segment(
    persona_attributes: dict,
    country_sentiments: dict,  # dict[segment_key, SegmentSentiment-dict]
) -> Optional[dict]:
    """
    Find the best-matching SegmentSentiment for a persona.

    Returns the SegmentSentiment dict, or None if no match found.
    """
    if not country_sentiments:
        return None

    # 1. Try exact key
    exact_key, _ = infer_segment_from_attributes(persona_attributes)
    if exact_key in country_sentiments:
        logger.debug("Exact segment match: %s", exact_key)
        return country_sentiments[exact_key]

    # 2. Fuzzy age-band match within same residence
    residence = str(persona_attributes.get("residence", "")).lower()
    age = str(persona_attributes.get("age", ""))
    age_band = _normalise_age_band(age)

    if residence and age_band:
        for key, segment in country_sentiments.items():
            if key.startswith(residence) and _age_bands_overlap(age_band, key):
                logger.debug("Fuzzy age match: %s → %s", exact_key, key)
                return segment

    # 3. Residence only
    if residence:
        for key, segment in country_sentiments.items():
            if key.startswith(residence):
                logger.debug("Residence-only match: %s → %s", exact_key, key)
                return segment

    # 4. First available
    first = next(iter(country_sentiments.values()))
    logger.debug("Fallback to first segment for key: %s", exact_key)
    return first


def _age_bands_overlap(age_band: str, segment_key: str) -> bool:
    """
    Check whether an age band string overlaps with an age band embedded in a segment key.
    e.g. "18-34" overlaps with "urban_18_34" but not "urban_35_54".
    """
    normalised = age_band.replace("-", "_").replace("+", "plus").lower()
    return normalised in segment_key
