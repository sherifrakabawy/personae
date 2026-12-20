# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Persona Memory — retrievable personal history from timeline DayRecords.

Each persona accumulates memories from their daily timeline:
  - Recent days (last 7): full emotional state + events + topics
  - Significant events: flagged events stored permanently
  - Emotional trajectory: 30-day rolling mood

This module provides two key outputs:
  1. to_world_context() — injected into build_deep_chat_prompt's world_context
     so the persona's voice reflects their current emotional state and recent life
  2. recall(query) — searches memory for relevant events, used when
     someone asks "how's your kid?" or "did you watch the match?"

Storage: output/memory/{persona_id[:8]}/events.jsonl (append-only)
Recent days: read from timeline store directly (no duplication)
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from .schema import DayRecord, PersonalEvent
from .store import TimelineStore

log = logging.getLogger(__name__)


class PersonaMemory:
    """
    Manages a single persona's memory — recent history + significant events.
    """

    def __init__(
        self,
        persona_id: str,
        persona_name: str,
        timeline_store: TimelineStore,
        memory_dir: Path,
    ):
        self.persona_id = persona_id
        self.persona_name = persona_name
        self.timeline = timeline_store
        self.memory_dir = memory_dir
        self._events_path = memory_dir / persona_id[:8] / "events.jsonl"

    # ── Write ─────────────────────────────────────────────────────────────────

    def save_significant_events(self, record: DayRecord) -> None:
        """Persist significant events from a DayRecord to long-term memory."""
        if not record.is_significant:
            return

        entries = []

        # Personal events with high impact
        for pe in record.personal_events:
            if abs(pe.mood_impact) >= 0.15:
                entries.append({
                    "date": record.date,
                    "type": "personal_event",
                    "event_type": pe.event_type,
                    "description_ar": pe.description_ar,
                    "description_en": pe.description_en,
                    "mood_impact": pe.mood_impact,
                    "category": pe.category,
                })

        # Major mood shifts
        if abs(record.emotional_state.mood_delta) >= 0.3:
            entries.append({
                "date": record.date,
                "type": "mood_shift",
                "valence": record.emotional_state.valence,
                "delta": record.emotional_state.mood_delta,
                "reason": record.significance_reason,
            })

        # Holidays experienced
        if record.is_holiday:
            entries.append({
                "date": record.date,
                "type": "holiday",
                "events": record.active_events,
            })

        # Football results (for fans)
        if record.football_result and abs(record.football_mood) > 0.1:
            entries.append({
                "date": record.date,
                "type": "football",
                "result": record.football_result,
                "mood": record.football_mood,
            })

        if entries:
            self._events_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._events_path, "a", encoding="utf-8") as f:
                for e in entries:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_recent_days(self, n: int = 7) -> list[DayRecord]:
        """Get last N days of timeline records."""
        today = date.today()
        start = (today - timedelta(days=n)).isoformat()
        end = today.isoformat()
        return self.timeline.read_range(self.persona_id, start, end)

    def get_significant_events(self, max_events: int = 20) -> list[dict]:
        """Get all significant events from long-term memory."""
        if not self._events_path.exists():
            return []
        events = []
        for line in self._events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events[-max_events:]

    # ── Context builders ──────────────────────────────────────────────────────

    # English → Egyptian Arabic calendar mapping
    _CALENDAR_AR = {
        "Coptic Easter": "عيد القيامة",
        "Coptic Christmas": "عيد الميلاد المجيد",
        "Eid al-Fitr": "عيد الفطر",
        "Eid al-Adha": "عيد الأضحى",
        "Mawlid al-Nabi": "المولد النبوي",
        "Islamic New Year": "رأس السنة الهجرية",
        "Revolution Day": "ذكرى ثورة يناير",
        "October War": "نصر أكتوبر",
        "Labour Day": "عيد العمال",
        "Sinai Liberation": "تحرير سيناء",
        "Sham el-Nessim": "شم النسيم",
        "June 30 Revolution": "ثورة ٣٠ يونيو",
        "Armed Forces Day": "عيد القوات المسلحة",
        "Summer break": "الأجازة الصيفي",
        "Mid-year break": "أجازة نص السنة",
    }

    def _to_ar(self, text: str) -> str:
        """Convert English event/calendar name to Arabic if possible, skip if no mapping."""
        ar = self._CALENDAR_AR.get(text)
        if ar:
            return ar
        # Already Arabic? keep it
        if any(c > '\u0600' for c in text):
            return text
        # No mapping and English — skip
        return ""

    def to_world_context(self) -> str:
        """
        إنت عارف إيه اللي حصلك النهارده والأسبوع ده.
        الكلام ده في دماغك — متسردوش زي قايمة، اذكر بس اللي ييجي في السياق.
        كل الكلام هنا بالعامية المصرية.
        """
        recent = self.get_recent_days(7)
        if not recent:
            return ""

        today_rec = recent[-1] if recent else None
        lines = []

        if today_rec:
            # مودك النهارده
            v = today_rec.emotional_state.valence
            if v < -0.3:
                lines.append("إنت مش كويس النهارده خالص — يوم وحش")
            elif v < -0.1:
                lines.append("إنت مش في أحسن حالاتك النهارده")
            elif v > 0.3:
                lines.append("إنت مبسوط النهارده الحمد لله")
            elif v > 0.1:
                lines.append("الحمد لله يوم كويس")
            # يوم عادي = don't mention mood at all

            # حاجات حصلتلك النهارده — في دماغك بس متحكيش كلها
            if today_rec.personal_events:
                summaries = [pe.description_ar for pe in today_rec.personal_events]
                lines.append(f"(إنت عارف إن النهارده: {' و'.join(summaries)})")

            # أجازات ومناسبات — بالعامية بس
            if today_rec.is_holiday:
                ar_events = [self._to_ar(e) for e in today_rec.active_events[:3]]
                ar_events = [e for e in ar_events if e]
                if ar_events:
                    lines.append(f"النهارده {'، '.join(ar_events)}")
            if today_rec.is_ramadan:
                lines.append("إنت صايم — رمضان")
            if today_rec.is_friday:
                lines.append("النهارده الجمعة")

            # كورة
            if today_rec.football_result:
                if today_rec.football_mood > 0.1:
                    lines.append(f"النتيجة: {today_rec.football_result} — إنت فرحان")
                elif today_rec.football_mood < -0.1:
                    lines.append(f"النتيجة: {today_rec.football_result} — إنت زعلان")

            # جو
            if today_rec.weather_notable:
                lines.append(f"الجو: {today_rec.weather_notable}")

        # اللي فاكره من الأسبوع — ذكريات مش تقرير
        if len(recent) > 1:
            week_memories = []
            for r in recent[:-1]:
                for pe in r.personal_events:
                    if abs(pe.mood_impact) >= 0.15:
                        week_memories.append(pe.description_ar)
                if r.football_result and abs(r.football_mood) > 0.1:
                    week_memories.append(f"ماتش {r.football_result}")
            if week_memories:
                lines.append(f"(فاكر من الأسبوع ده: {' / '.join(week_memories[:5])})")

        # مسار المود العام
        if today_rec:
            traj = today_rec.emotional_state.trajectory
            if traj < -0.2:
                lines.append("(الفترة دي صعبة عليك عموماً)")
            elif traj > 0.2:
                lines.append("(الفترة دي ماشية كويس)")

        if not lines:
            return ""

        # Wrapper instruction — in Egyptian Arabic
        header = "(دي حاجات إنت عارفها عن يومك — متقولش كل حاجة مرة واحدة، اذكر بس اللي ييجي في الكلام)"
        return header + "\n" + "\n".join(lines)

    def recall(self, query: str, max_results: int = 5) -> str:
        """
        Search persona's memory for events relevant to a query.

        Used when someone asks "how's your kid?" or "what happened last week?"
        Simple keyword matching — no embeddings needed at this scale.

        Returns formatted Arabic text block.
        """
        query_lower = query.lower()
        recent = self.get_recent_days(14)  # 2 weeks lookback
        significant = self.get_significant_events(30)

        # Keyword mappings — both English AND Arabic triggers
        _KEYWORD_MAP = {
            # English triggers
            "kid": ["child_sick"], "child": ["child_sick"], "children": ["child_sick"],
            "sick": ["child_sick", "minor_illness"], "ill": ["child_sick", "minor_illness"],
            "match": ["football"], "football": ["football"], "game": ["football"],
            "holiday": ["holiday"], "vacation": ["holiday"],
            "work": ["good_work_day", "bad_work_day", "salary_delay"],
            "salary": ["salary_delay", "bonus_received"], "money": ["salary_delay", "unexpected_expense", "price_shock"],
            "car": ["car_breakdown", "traffic_nightmare"], "traffic": ["traffic_nightmare"],
            "weather": ["weather"], "family": ["family_visit", "family_argument"],
            "wedding": ["neighbor_wedding"],
            # Arabic triggers — عامية
            "عيال": ["child_sick"], "عيل": ["child_sick"], "ولاد": ["child_sick"],
            "ولد": ["child_sick"], "بنت": ["child_sick"],
            "تعبان": ["child_sick", "minor_illness"], "مريض": ["child_sick", "minor_illness"],
            "دكتور": ["minor_illness", "doctor_visit"],
            "ماتش": ["football"], "كورة": ["football"], "مباراة": ["football"],
            "أهلي": ["football"], "زمالك": ["football"],
            "أجازة": ["holiday"], "عيد": ["holiday"], "إجازة": ["holiday"],
            "شغل": ["good_work_day", "bad_work_day", "salary_delay"],
            "مرتب": ["salary_delay", "bonus_received"],
            "فلوس": ["salary_delay", "unexpected_expense", "price_shock", "bonus_received"],
            "مصاريف": ["unexpected_expense"], "أسعار": ["price_shock"],
            "عربية": ["car_breakdown", "traffic_nightmare"], "زحمة": ["traffic_nightmare"],
            "أهل": ["family_visit", "family_argument"], "عيلة": ["family_visit", "family_argument"],
            "خناقة": ["family_argument"], "فرح": ["neighbor_wedding"],
            "صحاب": ["good_conversation"], "قعدة": ["good_conversation"],
            "حوالة": ["received_remittance"],
        }

        # Find matching keywords
        matched_types = set()
        for keyword, event_types in _KEYWORD_MAP.items():
            if keyword in query_lower:
                matched_types.update(event_types)

        results = []

        # Search recent DayRecords
        for r in reversed(recent):
            for pe in r.personal_events:
                if pe.event_type in matched_types or any(kw in pe.description_ar for kw in matched_types):
                    results.append({
                        "date": r.date,
                        "text": pe.description_ar,
                        "type": pe.event_type,
                    })
            if r.football_result and "football" in matched_types:
                results.append({
                    "date": r.date,
                    "text": f"⚽ {r.football_result}",
                    "type": "football",
                })
            if r.is_holiday and "holiday" in matched_types:
                ar_evts = [self._to_ar(e) for e in r.active_events[:2]]
                ar_evts = [e for e in ar_evts if e]
                if ar_evts:
                    results.append({
                        "date": r.date,
                        "text": "، ".join(ar_evts),
                        "type": "holiday",
                    })

        # Search significant events
        for e in reversed(significant):
            etype = e.get("event_type", e.get("type", ""))
            if etype in matched_types:
                results.append({
                    "date": e.get("date", ""),
                    "text": e.get("description_ar", e.get("result", str(e))),
                    "type": etype,
                })

        # Deduplicate and limit
        seen = set()
        unique = []
        for r in results:
            key = f"{r['date']}:{r['type']}"
            if key not in seen:
                seen.add(key)
                unique.append(r)

        if not unique:
            return ""

        lines = ["(إنت فاكر الحاجات دي من الأيام اللي فاتت:)"]
        for r in unique[:max_results]:
            lines.append(f"  - {r['text']}")

        return "\n".join(lines)
