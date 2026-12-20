# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M4 Daily Timeline Runner — batch processor for all personas.

Processes one day for all personas:
  1. Build world state (DailyDigestComposer)
  2. For each persona: compute DayRecord (no LLM)
  3. Write all records to timeline store
  4. Log summary statistics

Usage:
    from packages.timeline.runner import DailyTimelineRunner

    runner = DailyTimelineRunner(personas_dir, timeline_dir)
    summary = await runner.run_day("2026-04-12")
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Optional

from .engine import TimelineEngine
from .schema import DayRecord, PersonalEvent
from .store import TimelineStore

log = logging.getLogger(__name__)


class DailyTimelineRunner:
    """
    Orchestrates a single day's timeline processing for all personas.
    """

    def __init__(
        self,
        personas_dir: Path,
        timeline_dir: Path,
    ):
        self.personas_dir = personas_dir
        self.timeline_dir = timeline_dir
        self.engine = TimelineEngine()
        self.store = TimelineStore(timeline_dir)

    def _load_personas(self) -> list[dict]:
        """Load all persona JSON files."""
        personas = []
        for f in self.personas_dir.rglob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if d.get("sections", {}).get("identity"):
                    personas.append(d)
            except Exception:
                pass
        return personas

    async def run_day(
        self,
        target_date: str,
        skip_existing: bool = True,
    ) -> dict:
        """
        Process one day for all personas.

        Returns summary dict with statistics.
        """
        t0 = time.time()

        # Load personas
        personas = self._load_personas()
        log.info("Timeline: processing %d personas for %s", len(personas), target_date)

        # Build world state
        from packages.world_feed.daily_digest import DailyDigestComposer
        from datetime import date as _date
        _target = _date.fromisoformat(target_date) if isinstance(target_date, str) else target_date
        composer = DailyDigestComposer(target_date=_target)
        try:
            await composer.build(auto_save=True)
        except Exception as exc:
            log.warning("DailyDigest build failed (will use fallback): %s", exc)

        # Process each persona
        records: list[DayRecord] = []
        skipped = 0
        event_counter: Counter = Counter()
        mood_sum = 0.0

        for persona in personas:
            pid = persona["persona_id"]

            # Skip if already processed
            if skip_existing and self.store.has_day(pid, target_date):
                skipped += 1
                continue

            v = persona.get("demographic_vector", {})

            # Get persona-specific digest
            try:
                digest = composer.for_persona(
                    governorate=v.get("governorate", "Cairo"),
                    interests=self._extract_interests(persona),
                    demographics=self._extract_demographics(v),
                    football_club=v.get("football_club", ""),
                    is_muslim="muslim" in v.get("religion", ""),
                )
                digest_dict = digest.to_dict() if hasattr(digest, "to_dict") else digest.__dict__
            except Exception as exc:
                log.debug("Digest failed for %s: %s", pid[:8], exc)
                # Minimal fallback digest
                digest_dict = {
                    "date": target_date,
                    "calendar": {"is_friday": False, "is_holiday": False, "is_ramadan": False},
                    "mood_modifiers": {},
                    "hot_topics": [],
                    "weather": {},
                    "football": [],
                }

            # Get previous trajectory
            prev = self.store.last_record(pid)
            prev_trajectory = prev.emotional_state.trajectory if prev else 0.0
            lingering = []
            if prev:
                for pe in prev.personal_events:
                    if pe.duration_days > 1:
                        lingering.append(pe)

            # Process
            record = self.engine.process_day(
                persona=persona,
                digest=digest_dict,
                prev_trajectory=prev_trajectory,
                lingering_events=lingering,
            )
            records.append(record)

            # Stats
            mood_sum += record.emotional_state.valence
            for pe in record.personal_events:
                event_counter[pe.event_type] += 1

        # Write all records
        if records:
            self.store.write_batch(records)

        # Save significant events to persona memory
        from .memory import PersonaMemory
        memory_dir = self.timeline_dir.parent / "memory"
        for record in records:
            if record.is_significant:
                mem = PersonaMemory(
                    persona_id=record.persona_id,
                    persona_name="",
                    timeline_store=self.store,
                    memory_dir=memory_dir,
                )
                mem.save_significant_events(record)

        elapsed = time.time() - t0

        # Summary
        n_processed = len(records)
        avg_mood = mood_sum / n_processed if n_processed else 0
        significant = sum(1 for r in records if r.is_significant)

        summary = {
            "date": target_date,
            "personas_total": len(personas),
            "processed": n_processed,
            "skipped": skipped,
            "significant_days": significant,
            "avg_valence": round(avg_mood, 4),
            "personal_events": dict(event_counter.most_common(10)),
            "elapsed_seconds": round(elapsed, 2),
        }

        log.info(
            "Timeline complete: %d processed, %d skipped, avg mood %.3f, "
            "%d significant, %.1fs",
            n_processed, skipped, avg_mood, significant, elapsed,
        )

        return summary

    def _extract_interests(self, persona: dict) -> list[str]:
        """Extract interest categories from persona for topic relevance scoring."""
        interests = []
        v = persona.get("demographic_vector", {})
        sections = persona.get("sections", {})

        if v.get("football_club"):
            interests.append("sports")
        if v.get("religiosity") in ("religious", "very_religious"):
            interests.append("religious")
        if v.get("political_orientation") in ("active_opposition", "mild_opposition"):
            interests.append("political")
        if v.get("education") in ("university_plus",):
            interests.append("tech")

        # Check media_diet for additional interests
        media = sections.get("media_diet", {}).get("text", "").lower()
        if "tiktok" in media or "يوتيوب" in media:
            interests.append("entertainment")
        if "اقتصاد" in media or "economy" in media:
            interests.append("economic")

        return interests

    def _extract_demographics(self, v: dict) -> list[str]:
        """Extract demographic tags for topic relevance matching."""
        tags = []
        wealth = v.get("wealth_tier", "middle")
        if wealth in ("very_low", "low"):
            tags.append("lower_income")
        elif wealth in ("upper_middle", "high"):
            tags.append("upper_income")

        if v.get("gender") == "female":
            tags.append("women")
        if v.get("residence") == "rural":
            tags.append("rural")
        if v.get("age") in ("18-29",):
            tags.append("youth")
        if v.get("age") in ("60+",):
            tags.append("elderly")

        cluster = v.get("governorate_cluster", "")
        if cluster:
            tags.append(cluster)

        return tags
