# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Event Classification Pipeline — type, valence, intensity, duration, demographic relevance.

This module wraps the classification functions from hot_topics.engine and adds:
  - Intensity scoring (local noise → national crisis)
  - Duration classification (one-day vs ongoing)
  - Lifecycle tracking (emerging → peak → declining → dead)
  - Persona relevance scoring

Used by the daily digest composer to filter events per persona.
"""
from __future__ import annotations

import json
import logging
import pathlib
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from .hot_topics.schema import HotTopic, DailyHotTopics

logger = logging.getLogger(__name__)

_HISTORY_DIR = pathlib.Path(__file__).parents[2] / "output" / "hot_topics"


def update_lifecycle(today: DailyHotTopics, yesterday: DailyHotTopics | None) -> DailyHotTopics:
    """
    Update lifecycle stage of each topic by comparing with yesterday's topics.

    Lifecycle states:
      emerging  — first day seen, or intensity increasing
      peak      — intensity stable at high level (>0.6)
      declining — intensity dropped from yesterday
      dead      — was in yesterday but not in today (removed from output)
    """
    if not yesterday:
        # First day — everything is emerging
        for t in today.national:
            t.lifecycle = "emerging"
        return today

    # Build slug → topic map from yesterday's national list
    prev_slugs: dict[str, HotTopic] = {t.slug: t for t in yesterday.national}

    for t in today.national:
        prev = prev_slugs.get(t.slug)
        if not prev:
            t.lifecycle = "emerging"
        elif t.intensity >= prev.intensity * 0.9 and t.intensity >= 0.6:
            t.lifecycle = "peak"
        elif t.intensity < prev.intensity * 0.7:
            t.lifecycle = "declining"
        else:
            t.lifecycle = t.lifecycle or "emerging"

    # Propagate to regional/governorate layers
    slug_lifecycle = {t.slug: t.lifecycle for t in today.national}
    for topics in today.regional.values():
        for t in topics:
            t.lifecycle = slug_lifecycle.get(t.slug, t.lifecycle)
    for topics in today.governorate.values():
        for t in topics:
            t.lifecycle = slug_lifecycle.get(t.slug, t.lifecycle)

    return today


def load_previous_day(target_date: date) -> DailyHotTopics | None:
    """Load yesterday's hot topics from disk."""
    prev_date = target_date - timedelta(days=1)
    prev_path = _HISTORY_DIR / f"{prev_date.isoformat()}.json"
    if not prev_path.exists():
        return None
    try:
        with open(prev_path, encoding="utf-8") as f:
            return DailyHotTopics.from_dict(json.load(f))
    except Exception as exc:
        logger.warning("Failed to load previous day topics: %s", exc)
        return None


def score_persona_relevance(
    topic: HotTopic,
    persona_governorate: str,
    persona_interests: list[str],
    persona_demographics: list[str],
) -> float:
    """
    Score how relevant a topic is to a specific persona (0.0 - 1.0).

    Factors:
      - Location match (topic governorates ∩ persona governorate)
      - Demographic match (topic affected_demographics ∩ persona demographics)
      - Interest/category match
      - Base intensity
    """
    score = 0.0

    # Location relevance (0.3 weight)
    if topic.governorates:
        if persona_governorate in topic.governorates:
            score += 0.3
        elif any(g in topic.governorates for g in _region_for_gov(persona_governorate)):
            score += 0.15
    else:
        # National topic — baseline location relevance
        score += 0.10

    # Demographic relevance (0.3 weight)
    if topic.affected_demographics and persona_demographics:
        overlap = set(topic.affected_demographics) & set(persona_demographics)
        if overlap:
            score += 0.3 * (len(overlap) / len(topic.affected_demographics))

    # Interest match (0.2 weight)
    if topic.category in persona_interests:
        score += 0.2
    elif topic.category in ("economic", "political"):
        # Everyone cares about economy and politics to some degree
        score += 0.05

    # Intensity (0.2 weight)
    score += 0.2 * topic.intensity

    return min(score, 1.0)


def _region_for_gov(gov_code: str) -> list[str]:
    """Return all governorate codes in the same region."""
    from .schema import GOVERNORATES, REGIONS
    gov = GOVERNORATES.get(gov_code)
    if not gov:
        return []
    region = gov["region"]
    return REGIONS.get(region, [])


def filter_topics_for_persona(
    hot_topics: DailyHotTopics,
    persona_governorate: str,
    persona_interests: list[str],
    persona_demographics: list[str],
    max_topics: int = 10,
    min_relevance: float = 0.15,
) -> list[tuple[HotTopic, float]]:
    """
    Filter and rank hot topics for a specific persona.

    Returns:
        List of (topic, relevance_score) tuples, sorted by relevance descending.
    """
    # Combine national + this persona's governorate topics
    candidates: set[str] = set()
    all_topics: list[HotTopic] = []

    for t in hot_topics.national:
        if t.slug not in candidates:
            candidates.add(t.slug)
            all_topics.append(t)

    gov_topics = hot_topics.governorate.get(persona_governorate, [])
    for t in gov_topics:
        if t.slug not in candidates:
            candidates.add(t.slug)
            all_topics.append(t)

    # Score and filter
    scored = []
    for t in all_topics:
        rel = score_persona_relevance(t, persona_governorate, persona_interests, persona_demographics)
        if rel >= min_relevance:
            scored.append((t, rel))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_topics]
