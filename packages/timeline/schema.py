# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M4 Daily Timeline — Data model.

A DayRecord captures how a single persona experienced a single day.
No LLM is used to produce DayRecords — everything is deterministic
arithmetic from world state + persona profile + stochastic events.

The emotional_state is a compound signal:
  baseline     — long-term personality-derived set point (from emotional_profile)
  mood_delta   — today's shift from calendar + weather + football + events
  trajectory   — 30-day exponentially weighted moving average
  valence      — final combined state in [-1.0, 1.0]

Storage: one JSONL file per persona per month:
  output/timeline/{persona_id[:8]}/2026-04.jsonl
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from typing import Optional


@dataclass
class EmotionalState:
    """A persona's emotional state for one day."""
    baseline: float = 0.0       # personality set point [-1, 1] (stable)
    mood_delta: float = 0.0     # today's shift from world events
    trajectory: float = 0.0     # 30-day EWMA of valence
    valence: float = 0.0        # final: clamp(baseline + mood_delta, -1, 1)

    # Component breakdowns (for debugging / visualization)
    calendar_delta: float = 0.0
    environment_delta: float = 0.0
    football_delta: float = 0.0
    event_delta: float = 0.0
    personal_delta: float = 0.0  # stochastic personal events

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EmotionalState":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class PersonalEvent:
    """
    A stochastic personal event that happened to this persona today.

    These are NOT world events — they're life events drawn from
    conditional probability tables based on demographics.
    Examples: car broke down, child sick, got a raise, argument with spouse,
    neighbor wedding, received remittance from abroad.
    """
    event_type: str          # e.g. "car_breakdown", "child_sick", "wedding_invitation"
    description_ar: str      # short Arabic description
    description_en: str      # English equivalent
    mood_impact: float       # [-0.5, 0.5]
    category: str            # "family", "work", "health", "financial", "social"
    duration_days: int = 1   # how many days this lingers


@dataclass
class DayRecord:
    """
    One persona's experience of one day.

    This is the core M4 output — written once per persona per day,
    read by M5 (RAG reaction engine) to ground reactions in personal history.
    """
    persona_id: str
    date: str                           # ISO format YYYY-MM-DD
    day_of_week: str                    # "friday", "monday", etc.

    # Emotional state
    emotional_state: EmotionalState = field(default_factory=EmotionalState)

    # What happened to this persona today
    personal_events: list[PersonalEvent] = field(default_factory=list)

    # World events this persona was aware of (filtered by relevance)
    topics_seen: list[str] = field(default_factory=list)  # hot topic slugs
    top_topic: Optional[str] = None     # most relevant topic slug
    top_topic_relevance: float = 0.0

    # Calendar context
    is_holiday: bool = False
    is_ramadan: bool = False
    is_friday: bool = False
    active_events: list[str] = field(default_factory=list)  # calendar event names

    # Football (if persona cares)
    football_result: Optional[str] = None   # e.g. "الأهلي 2-1 الزمالك"
    football_mood: float = 0.0

    # Weather (notable only)
    weather_notable: Optional[str] = None   # e.g. "عاصفة ترابية" or "حر 45°"

    # Social media engagement estimate
    # How much time persona spent on social media today (hours, estimated)
    social_media_hours: float = 0.0

    # Memory flags
    is_significant: bool = False        # flagged for long-term memory
    significance_reason: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["emotional_state"] = self.emotional_state.to_dict()
        d["personal_events"] = [asdict(e) for e in self.personal_events]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DayRecord":
        es = EmotionalState.from_dict(d.pop("emotional_state", {}))
        pe = [PersonalEvent(**e) for e in d.pop("personal_events", [])]
        return cls(emotional_state=es, personal_events=pe,
                   **{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class PersonaTimeline:
    """Index of a persona's timeline state (kept in memory during processing)."""
    persona_id: str
    baseline_mood: float = 0.0      # derived from emotional_profile section
    trajectory: float = 0.0         # 30-day EWMA
    last_date: Optional[str] = None
    lingering_events: list[PersonalEvent] = field(default_factory=list)
    days_processed: int = 0
