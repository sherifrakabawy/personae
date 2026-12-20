# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Daily Digest Composer — combines all world feed data for a given day.

Per-persona digest: filtered environmental metrics + relevant hot topics +
calendar context + mood modifiers — all pure arithmetic, no LLM.

Every day's full world state is auto-saved to disk. Personas access a rolling
window of recent days (default 7) as background memory — just like a real
person remembers what happened this week.

Usage:
    composer = DailyDigestComposer(date.today())
    await composer.build()           # fetch + auto-save
    digest = composer.for_persona(   # per-persona filtered view with history
        governorate="cairo",
        interests=["sports", "economic"],
        demographics=["lower_income", "football_fans"],
        football_club="ahly",
        is_muslim=True,
        history_days=7,
    )
"""
from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

from .schema import GOVERNORATES, DailyMetrics
from .calendar import EgyptianCalendar
from .hot_topics.schema import DailyHotTopics, HotTopic
from .event_classifier import filter_topics_for_persona, update_lifecycle, load_previous_day

logger = logging.getLogger(__name__)

_OUTPUT_DIR = pathlib.Path(__file__).parents[2] / "output" / "daily_digest"


# ── Persistence helpers ──────────────────────────────────────────────────────

def _day_path(d: date) -> pathlib.Path:
    return _OUTPUT_DIR / f"{d.isoformat()}.json"


def save_daily(d: date, data: dict) -> pathlib.Path:
    """Save a full daily digest to disk."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = _day_path(d)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("Saved daily digest to %s (%dKB)", path, path.stat().st_size // 1024)
    return path


def load_daily(d: date) -> dict | None:
    """Load a saved daily digest from disk. Returns None if not found."""
    path = _day_path(d)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed to load digest for %s: %s", d, exc)
        return None


def available_days() -> list[date]:
    """List all dates with saved digests, newest first."""
    if not _OUTPUT_DIR.exists():
        return []
    days = []
    for f in _OUTPUT_DIR.glob("*.json"):
        try:
            days.append(date.fromisoformat(f.stem))
        except ValueError:
            pass
    return sorted(days, reverse=True)


# ── PersonaDigest ────────────────────────────────────────────────────────────

@dataclass
class PersonaDigest:
    """Filtered daily digest for one persona."""
    date: str
    governorate: str
    calendar: dict                              # day_context from EgyptianCalendar
    weather: Optional[dict] = None              # WeatherSnapshot summary
    prices: Optional[dict] = None               # CommodityPrices summary
    football: list[dict] = field(default_factory=list)
    hot_topics: list[dict] = field(default_factory=list)
    mood_modifiers: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)  # recent days' summaries

    def to_prompt_context(self) -> str:
        """
        Format as ambient context a real Egyptian would know from their phone.

        Rules (learned from testing):
        - NO commodity prices (causes economic fixation on every topic)
        - NO raw MSA headlines (contaminates colloquial voice)
        - YES: date, notable weather, holidays, football, entertainment
        - Hot topics: only short noun-phrases, no full MSA sentences
        """
        lines = [f"النهارده {self.date}"]

        # Calendar — only special events
        if self.calendar.get("is_holiday"):
            events = [e["name_ar"] for e in self.calendar.get("active_events", [])]
            lines.append(f"إجازة: {', '.join(events)}")
        if self.calendar.get("is_ramadan"):
            lines.append("رمضان")
        if self.calendar.get("is_friday"):
            lines.append("الجمعة")

        # Weather — only if notable
        if self.weather:
            if self.weather.get("is_dust_storm"):
                lines.append("عاصفة ترابية النهارده")
            elif self.weather.get("temp_max", 0) > 42:
                lines.append(f"حر شديد — {self.weather['temp_max']:.0f}°")
            elif self.weather.get("temp_max", 30) < 10:
                lines.append(f"برد — {self.weather['temp_max']:.0f}°")

        # Football results
        for m in self.football:
            if m.get("score"):
                lines.append(f"⚽ {m['home']} {m['score']} {m['away']}")

        # Hot topics — converted to short colloquial noun-phrases
        # Each persona sees a DIFFERENT selection of topics (seeded by governorate)
        # so not everyone leads with the same headline
        if self.hot_topics:
            _ECONOMIC_KW = {"أسعار", "غلاء", "جنيه", "دولار", "تضخم", "بنزين", "رواتب", "معاش"}
            non_economic = [
                t for t in self.hot_topics
                if not any(kw in t.get("title_ar", "") for kw in _ECONOMIC_KW)
            ]
            if non_economic:
                # Persona-specific shuffle: use governorate + date as seed
                import random as _rnd
                _topic_rng = _rnd.Random(hash(f"{self.governorate}:{self.date}"))
                # Weighted shuffle: higher relevance = more likely to appear
                # but NOT deterministic top-4 — gives variety across personas
                weighted = list(non_economic)
                _topic_rng.shuffle(weighted)
                # Re-sort partially: top relevant ones float up but with randomness
                weighted.sort(key=lambda t: -(t.get("persona_relevance", 0.5) + _topic_rng.random() * 0.5))

                lines.append("الناس بتتكلم عن:")
                for t in weighted[:4]:
                    title = t.get("title_ar", "")
                    # Truncate to short phrase — cut at first punctuation/conjunction
                    for sep in ["...", "،", " — ", " - ", "؟", " بعد ", " في إطار ", " خلال "]:
                        if sep in title:
                            title = title[:title.index(sep)]
                            break
                    title = title.strip()
                    if len(title) > 40:
                        title = title[:40].rsplit(" ", 1)[0]
                    if title:
                        lines.append(f"  - {title}")

        # History: holidays and football only
        if self.history:
            for day_summary in self.history:
                if day_summary.get("holiday"):
                    lines.append(f"{day_summary['date']}: {day_summary['holiday']}")
                if day_summary.get("football"):
                    lines.append(f"{day_summary['date']}: ⚽ {day_summary['football']}")

        return "\n".join(lines) if len(lines) > 1 else ""

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "governorate": self.governorate,
            "calendar": self.calendar,
            "weather": self.weather,
            "prices": self.prices,
            "football": self.football,
            "hot_topics": self.hot_topics,
            "mood_modifiers": self.mood_modifiers,
            "history": self.history,
        }


# ── DailyDigestComposer ─────────────────────────────────────────────────────

class DailyDigestComposer:
    """
    Builds the complete world state for a day, then provides
    per-persona filtered views with rolling history.
    """

    def __init__(self, target_date: date | None = None):
        self.date = target_date or date.today()
        self.calendar = EgyptianCalendar(self.date.year)
        self._metrics: dict[str, DailyMetrics] = {}
        self._hot_topics: Optional[DailyHotTopics] = None
        self._built = False

    async def build(self, auto_save: bool = True):
        """
        Fetch all world feed data for the day. Call once, query many.

        If today's digest already exists on disk, loads from cache instead of
        re-fetching (saves API calls). Pass auto_save=True (default) to persist.
        """
        # Try loading from disk first
        cached = load_daily(self.date)
        if cached and cached.get("metrics_by_governorate"):
            self._load_from_cached(cached)
            logger.info("Loaded daily digest from disk cache for %s", self.date)
            self._built = True
            return

        from .env_metrics import fetch_daily_metrics
        from .hot_topics.engine import HotTopicsEngine

        # Fetch environmental metrics
        self._metrics = await fetch_daily_metrics(self.date)
        logger.info("Environmental metrics: %d governorates", len(self._metrics))

        # Build hot topics
        engine = HotTopicsEngine(country="eg")
        self._hot_topics = await engine.build_daily(self.date)

        # Update lifecycle from previous day
        prev = load_previous_day(self.date)
        if prev:
            self._hot_topics = update_lifecycle(self._hot_topics, prev)

        logger.info("Hot topics: %d national, %d regions",
                     len(self._hot_topics.national), len(self._hot_topics.regional))
        self._built = True

        # Auto-save for future use
        if auto_save:
            self._save_full()

    def _save_full(self):
        """Save the complete daily state (all governorates + hot topics)."""
        data = {
            "date": self.date.isoformat(),
            "calendar": self.calendar.day_context(self.date),
            "metrics_by_governorate": {
                code: m.to_dict() for code, m in self._metrics.items()
            },
            "hot_topics": self._hot_topics.to_dict() if self._hot_topics else None,
        }
        save_daily(self.date, data)

        # Also save hot topics separately (for lifecycle tracking)
        if self._hot_topics:
            from .hot_topics.engine import _OUTPUT_DIR as ht_dir
            ht_dir.mkdir(parents=True, exist_ok=True)
            ht_path = ht_dir / f"{self.date.isoformat()}.json"
            with open(ht_path, "w", encoding="utf-8") as f:
                json.dump(self._hot_topics.to_dict(), f, ensure_ascii=False, indent=2)

    def _load_from_cached(self, cached: dict):
        """Rebuild internal state from a saved JSON digest."""
        from .schema import WeatherSnapshot, CommodityPrices, FootballMatch, DailyMetrics

        self._metrics = {}
        for code, m_dict in cached.get("metrics_by_governorate", {}).items():
            weather = None
            if m_dict.get("weather"):
                w = m_dict["weather"]
                weather = WeatherSnapshot(
                    governorate=code, date=m_dict["date"],
                    temp_max_c=w["temp_max_c"], temp_min_c=w["temp_min_c"],
                    humidity_pct=w.get("humidity_pct", 0),
                    precipitation_mm=w.get("precipitation_mm", 0),
                    wind_speed_kmh=w.get("wind_speed_kmh", 0),
                    weather_code=w.get("weather_code", 0),
                    is_dust_storm=w.get("is_dust_storm", False),
                )
            prices = None
            if m_dict.get("prices"):
                p = m_dict["prices"]
                prices = CommodityPrices(
                    date=m_dict["date"], governorate=code,
                    usd_egp=p.get("usd_egp"), chicken_kg=p.get("chicken_kg"),
                    tomatoes_kg=p.get("tomatoes_kg"), onions_kg=p.get("onions_kg"),
                    rice_kg=p.get("rice_kg"), oil_liter=p.get("oil_liter"),
                    fuel_92_liter=p.get("fuel_92_liter"),
                    gold_21k_gram=p.get("gold_21k_gram"),
                    bread_baladi=p.get("bread_baladi"),
                )
            football = []
            for fm in m_dict.get("football", []):
                score = fm.get("score")
                h_score, a_score = (None, None)
                if score and "-" in str(score):
                    parts = str(score).split("-")
                    try:
                        h_score, a_score = int(parts[0]), int(parts[1])
                    except (ValueError, IndexError):
                        pass
                football.append(FootballMatch(
                    date=m_dict["date"], competition=fm.get("competition", ""),
                    home_team=fm.get("home", ""), away_team=fm.get("away", ""),
                    home_score=h_score, away_score=a_score,
                    status="finished" if score else "scheduled",
                ))
            self._metrics[code] = DailyMetrics(
                date=m_dict["date"], governorate=code,
                weather=weather, prices=prices, football=football,
            )

        if cached.get("hot_topics"):
            self._hot_topics = DailyHotTopics.from_dict(cached["hot_topics"])
        else:
            self._hot_topics = None

    def _build_history(
        self,
        governorate: str,
        interests: list[str],
        demographics: list[str],
        football_club: str,
        is_muslim: bool,
        history_days: int,
    ) -> list[dict]:
        """
        Load recent days from disk and build compact summaries.
        Each day becomes 3-5 lines max — enough for memory, not overwhelming.
        """
        history: list[dict] = []

        for days_ago in range(1, history_days + 1):
            past_date = self.date - timedelta(days=days_ago)
            cached = load_daily(past_date)
            if not cached:
                continue

            day_summary: dict = {"date": past_date.isoformat()}

            # Weather for this governorate
            gov_metrics = cached.get("metrics_by_governorate", {}).get(governorate, {})
            if gov_metrics.get("weather"):
                day_summary["weather"] = gov_metrics["weather"].get("description", "")

            # Prices — just USD/EGP and one key commodity
            if gov_metrics.get("prices"):
                day_summary["prices"] = gov_metrics["prices"].get("summary", "")

            # Calendar — holidays
            cal_data = cached.get("calendar", {})
            active = cal_data.get("active_events", [])
            holidays = [e["name_ar"] for e in active
                        if e.get("category") in ("national", "islamic", "coptic")]
            if holidays:
                day_summary["holiday"] = ", ".join(holidays)

            # Top news event (first national hot topic)
            ht = cached.get("hot_topics", {})
            national = ht.get("national", [])
            if national:
                # Pick the top topic relevant to this persona's governorate
                gov_topics = ht.get("governorate", {}).get(governorate, [])
                top = gov_topics[0] if gov_topics else national[0]
                day_summary["top_event"] = top.get("title_ar", "")[:80]

            # Football results
            football = gov_metrics.get("football", [])
            results = [
                f"{m['home']} {m['score']} {m['away']}"
                for m in football if m.get("score")
            ]
            if results:
                day_summary["football"] = " | ".join(results[:2])

            history.append(day_summary)

        return history

    def for_persona(
        self,
        governorate: str,
        interests: list[str] | None = None,
        demographics: list[str] | None = None,
        football_club: str = "",
        is_muslim: bool = True,
        history_days: int = 7,
    ) -> PersonaDigest:
        """
        Build a persona-specific filtered digest with rolling history.

        Args:
            governorate:   Persona's governorate code
            interests:     Category interests
            demographics:  Demographic tags
            football_club: Club name for mood modifier
            is_muslim:     For Islamic event filtering
            history_days:  Number of past days to include as memory (default: 7)
        """
        if not self._built:
            raise RuntimeError("Call build() before for_persona()")

        interests = interests or []
        demographics = demographics or []

        # Calendar context
        cal_ctx = self.calendar.day_context(self.date)

        # Environmental metrics for this governorate
        metrics = self._metrics.get(governorate)
        weather_dict = None
        prices_dict = None
        football_list = []
        env_mood = {}

        if metrics:
            if metrics.weather:
                weather_dict = {
                    "temp_max": metrics.weather.temp_max_c,
                    "temp_min": metrics.weather.temp_min_c,
                    "description": metrics.weather.description,
                    "is_dust_storm": metrics.weather.is_dust_storm,
                }
            if metrics.prices:
                prices_dict = {
                    "usd_egp": metrics.prices.usd_egp,
                    "chicken_kg": metrics.prices.chicken_kg,
                    "summary": metrics.prices.summary_ar,
                }
            football_list = [
                {"home": m.home_team, "away": m.away_team,
                 "score": f"{m.home_score}-{m.away_score}" if m.status == "finished" else None,
                 "competition": m.competition}
                for m in metrics.football
            ]
            env_mood = metrics.mood_modifiers()

        # Hot topics filtered for this persona
        hot_topic_items = []
        if self._hot_topics:
            scored = filter_topics_for_persona(
                self._hot_topics,
                persona_governorate=governorate,
                persona_interests=interests,
                persona_demographics=demographics,
            )
            hot_topic_items = [
                {**t.to_dict(), "persona_relevance": round(rel, 3)}
                for t, rel in scored
            ]

        # Aggregate mood modifiers
        mood = {}
        for key, val in cal_ctx.get("mood_modifiers", {}).items():
            if key == "all" or key in demographics:
                mood["calendar"] = mood.get("calendar", 0) + val
        for key, val in env_mood.items():
            if key == "all":
                mood["environment"] = mood.get("environment", 0) + val
            elif key in demographics:
                mood["environment"] = mood.get("environment", 0) + val
            elif key.startswith("football_fans:") and football_club:
                club_in_key = key.split(":")[1]
                if club_in_key == football_club.lower().replace(" ", "_"):
                    mood["football"] = val

        # Load rolling history from saved digests
        history = self._build_history(
            governorate, interests, demographics, football_club, is_muslim, history_days,
        )

        return PersonaDigest(
            date=self.date.isoformat(),
            governorate=governorate,
            calendar=cal_ctx,
            weather=weather_dict,
            prices=prices_dict,
            football=football_list,
            hot_topics=hot_topic_items,
            mood_modifiers=mood,
            history=history,
        )

    async def build_and_save(self) -> pathlib.Path:
        """Build full digest and save. Returns path to saved file."""
        if not self._built:
            await self.build(auto_save=True)
        return _day_path(self.date)
