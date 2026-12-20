# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M4 Daily Timeline Engine — core processor.

Takes a DeepPersona + PersonaDigest for a given day and produces a DayRecord.
All computation is deterministic arithmetic — NO LLM calls.

The engine runs in three phases:
  1. Extract persona baseline mood from emotional_profile section
  2. Compute today's mood delta from world events + calendar + weather + football
  3. Generate stochastic personal events from demographic probability tables
  4. Update emotional trajectory (30-day EWMA)
  5. Flag significant days for long-term memory

Usage:
    from packages.timeline.engine import TimelineEngine

    engine = TimelineEngine()
    day_record = engine.process_day(persona_data, persona_digest, prev_trajectory=0.1)
"""
from __future__ import annotations

import hashlib
import logging
import random
from datetime import date
from typing import Optional

from .schema import DayRecord, EmotionalState, PersonalEvent, PersonaTimeline

log = logging.getLogger(__name__)

# EWMA decay factor: 0.9 means today's mood contributes 10%, history 90%
_EWMA_ALPHA = 0.1

# Significance thresholds
_SIGNIFICANT_MOOD_SHIFT = 0.3   # |delta| > 0.3 flags the day
_SIGNIFICANT_EVENT_IMPACT = 0.3


class TimelineEngine:
    """
    Processes one day for one persona. Stateless — all state passed in/out.
    """

    def process_day(
        self,
        persona: dict,
        digest: dict,
        prev_trajectory: float = 0.0,
        lingering_events: list[PersonalEvent] = None,
        seed: Optional[int] = None,
    ) -> DayRecord:
        """
        Process a single day for a persona.

        Args:
            persona: deep persona JSON dict (with demographic_vector, sections)
            digest: PersonaDigest dict (from DailyDigestComposer.for_persona())
            prev_trajectory: previous day's emotional trajectory (EWMA)
            lingering_events: personal events still in effect from prior days
            seed: RNG seed for reproducibility (default: hash of persona_id + date)

        Returns:
            DayRecord for this persona on this day
        """
        pid = persona.get("persona_id", "unknown")
        v = persona.get("demographic_vector", {})
        target_date = digest.get("date", "")

        # Deterministic RNG per persona per day
        if seed is None:
            seed = int(hashlib.md5(f"{pid}:{target_date}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)

        # Phase 1: baseline mood
        baseline = self._extract_baseline_mood(persona)

        # Phase 2: mood deltas from world
        cal_delta = self._calendar_mood(digest, v)
        env_delta = self._environment_mood(digest, v)
        fb_delta = self._football_mood(digest, v)
        event_delta = self._event_mood(digest, v)

        # Phase 3: personal stochastic events
        personal_events = self._generate_personal_events(v, rng, digest)

        # Include lingering events from prior days
        active_lingering = []
        for le in (lingering_events or []):
            if le.duration_days > 1:
                le.duration_days -= 1
                active_lingering.append(le)

        all_personal = personal_events + active_lingering
        personal_delta = sum(e.mood_impact for e in all_personal)

        # Phase 4: compute final emotional state
        total_delta = cal_delta + env_delta + fb_delta + event_delta + personal_delta
        valence = max(-1.0, min(1.0, baseline + total_delta))

        # EWMA trajectory update
        trajectory = _EWMA_ALPHA * valence + (1 - _EWMA_ALPHA) * prev_trajectory

        emotional_state = EmotionalState(
            baseline=baseline,
            mood_delta=total_delta,
            trajectory=round(trajectory, 4),
            valence=round(valence, 4),
            calendar_delta=round(cal_delta, 4),
            environment_delta=round(env_delta, 4),
            football_delta=round(fb_delta, 4),
            event_delta=round(event_delta, 4),
            personal_delta=round(personal_delta, 4),
        )

        # Calendar context
        cal = digest.get("calendar", {})
        active_events_raw = cal.get("active_events", [])
        active_event_names = [e.get("name_en", "") for e in active_events_raw] if isinstance(active_events_raw, list) else []

        # Topics seen — pick top topic with some randomness so not everyone fixates on #1
        hot_topics = digest.get("hot_topics", [])
        topics_seen = [t.get("slug", "") for t in hot_topics if t.get("persona_relevance", 0) > 0.15]
        if hot_topics:
            # Weighted random from top 5 topics (higher relevance = more likely to be "the thing on your mind")
            top_candidates = hot_topics[:min(5, len(hot_topics))]
            weights = [t.get("persona_relevance", 0.5) + 0.1 for t in top_candidates]
            chosen = rng.choices(top_candidates, weights=weights, k=1)[0]
            top_topic = chosen.get("slug")
            top_topic_rel = chosen.get("persona_relevance", 0)
        else:
            top_topic = None
            top_topic_rel = 0

        # Football result
        football_result = None
        football_matches = digest.get("football", [])
        club = v.get("football_club", "")
        for m in football_matches:
            if club and (club.lower() in m.get("home", "").lower() or
                         club.lower() in m.get("away", "").lower()):
                score = m.get("score")
                if score:
                    football_result = f"{m['home']} {score} {m['away']}"
                break

        # Weather notable
        weather = digest.get("weather", {})
        weather_notable = None
        if weather:
            if weather.get("is_dust_storm"):
                weather_notable = "عاصفة ترابية"
            elif weather.get("temp_max", 0) >= 42:
                weather_notable = f"حر شديد — {weather['temp_max']}°"
            elif weather.get("temp_max", 20) <= 8:
                weather_notable = f"برد قارس — {weather['temp_max']}°"

        # Social media hours estimate
        social_hours = self._estimate_social_hours(v, cal, rng)

        # Day of week
        try:
            d = date.fromisoformat(target_date)
            dow = d.strftime("%A").lower()
        except (ValueError, TypeError):
            dow = "unknown"

        # Significance check
        is_significant = (
            abs(total_delta) >= _SIGNIFICANT_MOOD_SHIFT
            or any(abs(e.mood_impact) >= _SIGNIFICANT_EVENT_IMPACT for e in personal_events)
            or cal.get("is_holiday", False)
        )
        sig_reason = None
        if is_significant:
            reasons = []
            if abs(total_delta) >= _SIGNIFICANT_MOOD_SHIFT:
                reasons.append(f"mood shift {total_delta:+.2f}")
            if cal.get("is_holiday"):
                reasons.append("holiday")
            for e in personal_events:
                if abs(e.mood_impact) >= _SIGNIFICANT_EVENT_IMPACT:
                    reasons.append(e.event_type)
            sig_reason = "; ".join(reasons)

        return DayRecord(
            persona_id=pid,
            date=target_date,
            day_of_week=dow,
            emotional_state=emotional_state,
            personal_events=personal_events,
            topics_seen=topics_seen,
            top_topic=top_topic,
            top_topic_relevance=round(top_topic_rel, 3),
            is_holiday=cal.get("is_holiday", False),
            is_ramadan=cal.get("is_ramadan", False),
            is_friday=cal.get("is_friday", False),
            active_events=active_event_names,
            football_result=football_result,
            football_mood=round(fb_delta, 4),
            weather_notable=weather_notable,
            social_media_hours=round(social_hours, 1),
            is_significant=is_significant,
            significance_reason=sig_reason,
        )

    # ── Phase 1: Baseline mood ────────────────────────────────────────────────

    def _extract_baseline_mood(self, persona: dict) -> float:
        """
        Extract personality-level baseline mood from emotional_profile section.

        Simple heuristic: count positive vs negative keywords in the section.
        Returns a value in [-0.3, 0.3] — most people are near 0 (neutral baseline).
        """
        ep = persona.get("sections", {}).get("emotional_profile", {}).get("text", "")
        if not ep:
            return 0.0

        # Positive signals
        pos_words = ["happy", "proud", "joy", "laugh", "love", "سعيد", "فخور", "ضحك",
                     "حب", "بيفرح", "مبسوط", "ربنا"]
        neg_words = ["angry", "fear", "stress", "worry", "غضب", "خوف", "قلق", "ضغط",
                     "بيزعل", "متوتر", "خايف"]

        ep_lower = ep.lower()
        pos_count = sum(1 for w in pos_words if w in ep_lower)
        neg_count = sum(1 for w in neg_words if w in ep_lower)

        if pos_count + neg_count == 0:
            return 0.0

        ratio = (pos_count - neg_count) / (pos_count + neg_count)
        return round(max(-0.3, min(0.3, ratio * 0.3)), 3)

    # ── Phase 2: World mood deltas ────────────────────────────────────────────

    def _calendar_mood(self, digest: dict, v: dict) -> float:
        """Mood delta from calendar events (holidays, Ramadan, exams, etc.)."""
        mood_mods = digest.get("mood_modifiers", {})
        cal_mod = mood_mods.get("calendar", 0.0)
        if isinstance(cal_mod, dict):
            # Segment-keyed — find applicable ones
            total = 0.0
            religion = v.get("religion", "")
            for seg, val in cal_mod.items():
                if seg == "all":
                    total += val
                elif seg == "muslim" and "muslim" in religion:
                    total += val
                elif seg == "christian" and "christian" in religion:
                    total += val
            return total
        return float(cal_mod)

    def _environment_mood(self, digest: dict, v: dict) -> float:
        """Mood delta from weather, power cuts, traffic."""
        mood_mods = digest.get("mood_modifiers", {})
        env_mod = mood_mods.get("environment", 0.0)
        if isinstance(env_mod, dict):
            total = env_mod.get("all", 0.0)
            employment = v.get("employment", "")
            if "outdoor" in employment or "agriculture" in employment:
                total += env_mod.get("outdoor_workers", 0.0)
            if v.get("residence") == "rural":
                total += env_mod.get("rural", 0.0)
            return total
        return float(env_mod)

    def _football_mood(self, digest: dict, v: dict) -> float:
        """Mood delta from football results."""
        mood_mods = digest.get("mood_modifiers", {})
        fb_mod = mood_mods.get("football", 0.0)
        club = v.get("football_club", "")
        investment = v.get("football_emotional_investment", "moderate")

        if not club or isinstance(fb_mod, (int, float)):
            return float(fb_mod) if club else 0.0

        if isinstance(fb_mod, dict):
            key = f"football_fans:{club.lower()}"
            base = fb_mod.get(key, 0.0)
            # Scale by emotional investment
            scale = {"very_high": 1.5, "high": 1.2, "moderate": 1.0, "casual": 0.5, "none": 0.0}
            return base * scale.get(investment, 1.0)

        return 0.0

    def _event_mood(self, digest: dict, v: dict) -> float:
        """Mood delta from hot topics (news, events)."""
        hot_topics = digest.get("hot_topics", [])
        if not hot_topics:
            return 0.0

        total = 0.0
        for topic in hot_topics[:5]:  # top 5 relevant topics
            relevance = topic.get("persona_relevance", 0.0)
            intensity = topic.get("intensity", 0.0)
            valence_str = topic.get("emotional_valence", "ambiguous")

            valence_map = {"positive": 0.15, "negative": -0.15, "mixed": -0.05, "ambiguous": 0.0}
            base_impact = valence_map.get(valence_str, 0.0)

            total += base_impact * intensity * relevance

        return max(-0.3, min(0.3, total))

    # ── Phase 3: Personal stochastic events ───────────────────────────────────

    def _generate_personal_events(
        self, v: dict, rng: random.Random, digest: dict
    ) -> list[PersonalEvent]:
        """
        Generate random personal events based on demographic probability tables.

        Most days: nothing happens (85-90%).
        Some days: a minor event (8-12%).
        Rare days: a major event (1-3%).
        """
        events = []
        wealth = v.get("wealth_tier", "middle")
        owns_car = v.get("owns_car", False)
        has_kids = v.get("marital_status") in ("married", "widowed", "divorced")
        employment = v.get("employment", "")
        age = v.get("age", "30-44")
        gender = v.get("gender", "")

        # Daily event probability tables
        # (event_type, description_ar, description_en, mood_impact, category, probability, condition)
        event_table = [
            # Family events
            ("child_sick", "الولد/البنت تعبان", "Child is sick", -0.20, "health", 0.015, has_kids),
            ("family_argument", "خناقة في البيت", "Family argument", -0.15, "family", 0.02, True),
            ("family_visit", "زيارة أهل", "Family visit", 0.10, "family", 0.04, True),
            ("neighbor_wedding", "فرح في الحارة", "Neighborhood wedding", 0.08, "social", 0.01, True),
            ("birth_in_family", "مولود جديد في العيلة", "New baby in extended family", 0.25, "family", 0.003, True),
            ("death_in_community", "وفاة حد من المعارف", "Death of an acquaintance", -0.30, "social", 0.005, True),

            # Work events
            ("good_work_day", "يوم شغل كويس", "Good day at work", 0.10, "work", 0.05, bool(employment)),
            ("bad_work_day", "مشكلة في الشغل", "Problem at work", -0.12, "work", 0.03, bool(employment)),
            ("salary_delay", "المرتب اتأخر", "Salary delayed", -0.25, "financial", 0.02, bool(employment)),
            ("bonus_received", "مكافأة أو حافز", "Bonus received", 0.20, "financial", 0.005, bool(employment)),

            # Financial events
            ("unexpected_expense", "مصاريف مفاجئة", "Unexpected expense", -0.20, "financial", 0.03, True),
            ("price_shock", "الأسعار زادت تاني", "Prices went up again", -0.10, "financial", 0.04, wealth in ("very_low", "low")),
            ("received_remittance", "حوالة من برا", "Remittance received from abroad", 0.25, "financial", 0.008, True),

            # Health
            ("minor_illness", "صداع أو برد", "Headache or cold", -0.08, "health", 0.04, True),
            ("doctor_visit", "زيارة دكتور", "Doctor visit", -0.10, "health", 0.01, age in ("45-59", "60+")),

            # Car (if applicable)
            ("car_breakdown", "العربية عطلت", "Car broke down", -0.25, "financial", 0.01, owns_car),
            ("traffic_nightmare", "زحمة رهيبة", "Terrible traffic", -0.08, "daily", 0.06, owns_car),

            # Social / mood
            ("good_conversation", "قعدة حلوة مع صحاب", "Nice time with friends", 0.12, "social", 0.05, True),
            ("loneliness", "يوم وحدة", "Lonely day", -0.10, "social", 0.02, v.get("marital_status") == "single"),
            ("religious_moment", "لحظة روحانية", "Spiritual moment", 0.10, "spiritual", 0.03, True),
        ]

        for (etype, desc_ar, desc_en, impact, cat, prob, condition) in event_table:
            if condition and rng.random() < prob:
                events.append(PersonalEvent(
                    event_type=etype,
                    description_ar=desc_ar,
                    description_en=desc_en,
                    mood_impact=impact,
                    category=cat,
                    duration_days=2 if abs(impact) > 0.2 else 1,
                ))

        return events

    # ── Social media estimate ─────────────────────────────────────────────────

    def _estimate_social_hours(self, v: dict, cal: dict, rng: random.Random) -> float:
        """Estimate daily social media hours based on demographics + day type."""
        base = 2.0  # average Egyptian: ~2 hours/day

        age = v.get("age", "30-44")
        if age == "18-29":
            base = 3.5
        elif age == "60+":
            base = 1.0

        if not v.get("has_internet"):
            base *= 0.3

        # Friday / holiday: more time
        if cal.get("is_friday") or cal.get("is_holiday"):
            base *= 1.3

        # Ramadan: more evening social media
        if cal.get("is_ramadan"):
            base *= 1.4

        # Add noise
        noise = rng.gauss(0, 0.5)
        return max(0.0, base + noise)
