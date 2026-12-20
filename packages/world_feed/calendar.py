# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Egyptian Annual Calendar — holidays, Islamic dates, school year, football, seasonal rhythms.

All dates are computed for a given Gregorian year.
Islamic dates use the Umm al-Qura calendar approximation.

Usage:
    cal = EgyptianCalendar(2026)
    cal.is_holiday(date(2026, 1, 7))  # True (Coptic Christmas)
    cal.season_modifiers(date(2026, 7, 15))  # {"summer_north_coast": True, ...}
    cal.day_context(date(2026, 3, 15))  # full context dict for that day
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional


# ── Islamic calendar approximation ───────────────────────────────────────────
# Uses the Umm al-Qura tabular approximation.
# For production accuracy, consider `hijri-converter` package.

def _hijri_new_year(gregorian_year: int) -> date:
    """Approximate Hijri New Year (1 Muharram) for a Gregorian year."""
    try:
        from hijri_converter import Hijri, Gregorian
        # Find which Hijri year starts in this Gregorian year
        h = Gregorian(gregorian_year, 6, 1).to_hijri()
        hy = h.year
        g = Hijri(hy, 1, 1).to_gregorian()
        if g.year == gregorian_year:
            return g
        g2 = Hijri(hy + 1, 1, 1).to_gregorian()
        return g2 if g2.year == gregorian_year else g
    except ImportError:
        # Fallback: rough approximation (Islamic year ≈ 354.37 days)
        # 1 Muharram 1445 ≈ 2023-07-19
        epoch = date(2023, 7, 19)
        hijri_year_days = 354.36667
        years_since = (gregorian_year - 2023)
        approx = epoch + timedelta(days=years_since * hijri_year_days)
        return approx


def _islamic_date(gregorian_year: int, hijri_month: int, hijri_day: int) -> date:
    """Convert an Islamic month/day to Gregorian for a given year."""
    try:
        from hijri_converter import Hijri, Gregorian
        h = Gregorian(gregorian_year, 6, 1).to_hijri()
        hy = h.year
        # Try current and next Hijri year, pick the one in target Gregorian year
        for candidate_hy in [hy, hy + 1, hy - 1]:
            try:
                g = Hijri(candidate_hy, hijri_month, hijri_day).to_gregorian()
                if g.year == gregorian_year:
                    return g
            except (ValueError, OverflowError):
                continue
        # Best effort
        return Hijri(hy, hijri_month, hijri_day).to_gregorian()
    except ImportError:
        # Rough fallback: offset from Hijri New Year
        hny = _hijri_new_year(gregorian_year)
        # Average month length ≈ 29.53 days
        day_offset = int((hijri_month - 1) * 29.53 + hijri_day - 1)
        return hny + timedelta(days=day_offset)


# ── Calendar data ────────────────────────────────────────────────────────────

@dataclass
class CalendarEvent:
    """A single calendar event."""
    name_en: str
    name_ar: str
    start: date
    end: date              # inclusive
    category: str          # "national", "islamic", "coptic", "school", "football", "seasonal"
    affects: str = "all"   # "all", "muslim", "christian", "students", "football_fans", etc.
    mood_modifier: float = 0.0  # baseline mood shift (-1 to +1)

    @property
    def duration_days(self) -> int:
        return (self.end - self.start).days + 1


class EgyptianCalendar:
    """
    Full Egyptian annual calendar for a given year.

    Combines fixed national holidays, Islamic holidays (computed),
    Coptic holidays, school calendar, football season, and seasonal rhythms.
    """

    def __init__(self, year: int):
        self.year = year
        self._events: list[CalendarEvent] = []
        self._build()

    def _build(self):
        y = self.year
        self._events = []
        self._add_national_holidays(y)
        self._add_islamic_holidays(y)
        self._add_coptic_holidays(y)
        self._add_school_calendar(y)
        self._add_football_season(y)
        self._add_seasonal_rhythms(y)

    def _add_national_holidays(self, y: int):
        fixed = [
            ("New Year",           "رأس السنة الميلادية",      date(y, 1, 1),  date(y, 1, 1),  0.1),
            ("January 25 Revolution", "ثورة ٢٥ يناير",         date(y, 1, 25), date(y, 1, 25), 0.05),
            ("Sinai Liberation",   "تحرير سيناء",              date(y, 4, 25), date(y, 4, 25), 0.05),
            ("Labour Day",         "عيد العمال",               date(y, 5, 1),  date(y, 5, 1),  0.0),
            ("June 30 Revolution", "ثورة ٣٠ يونيو",           date(y, 6, 30), date(y, 6, 30), 0.0),
            ("Armed Forces Day",   "عيد القوات المسلحة",       date(y, 10, 6), date(y, 10, 6), 0.05),
        ]
        for name_en, name_ar, start, end, mood in fixed:
            self._events.append(CalendarEvent(
                name_en=name_en, name_ar=name_ar, start=start, end=end,
                category="national", mood_modifier=mood,
            ))

    def _add_islamic_holidays(self, y: int):
        # Ramadan: month 9 of Islamic calendar, ~30 days
        ramadan_start = _islamic_date(y, 9, 1)
        ramadan_end = _islamic_date(y, 9, 29)
        self._events.append(CalendarEvent(
            name_en="Ramadan", name_ar="رمضان",
            start=ramadan_start, end=ramadan_end,
            category="islamic", affects="muslim", mood_modifier=0.05,
        ))

        # Eid al-Fitr: 1-3 Shawwal (month 10)
        eid_fitr_start = _islamic_date(y, 10, 1)
        self._events.append(CalendarEvent(
            name_en="Eid al-Fitr", name_ar="عيد الفطر",
            start=eid_fitr_start, end=eid_fitr_start + timedelta(days=2),
            category="islamic", affects="muslim", mood_modifier=0.30,
        ))

        # Eid al-Adha: 10-13 Dhu al-Hijjah (month 12)
        eid_adha_start = _islamic_date(y, 12, 10)
        self._events.append(CalendarEvent(
            name_en="Eid al-Adha", name_ar="عيد الأضحى",
            start=eid_adha_start, end=eid_adha_start + timedelta(days=3),
            category="islamic", affects="muslim", mood_modifier=0.25,
        ))

        # Islamic New Year: 1 Muharram
        islamic_ny = _islamic_date(y, 1, 1)
        self._events.append(CalendarEvent(
            name_en="Islamic New Year", name_ar="رأس السنة الهجرية",
            start=islamic_ny, end=islamic_ny,
            category="islamic", affects="muslim", mood_modifier=0.05,
        ))

        # Prophet's Birthday: 12 Rabi al-Awwal (month 3)
        mawlid = _islamic_date(y, 3, 12)
        self._events.append(CalendarEvent(
            name_en="Prophet's Birthday", name_ar="المولد النبوي",
            start=mawlid, end=mawlid,
            category="islamic", affects="muslim", mood_modifier=0.15,
        ))

        # Laylat al-Qadr (approx): 27 Ramadan
        laylat = _islamic_date(y, 9, 27)
        self._events.append(CalendarEvent(
            name_en="Laylat al-Qadr", name_ar="ليلة القدر",
            start=laylat, end=laylat,
            category="islamic", affects="muslim", mood_modifier=0.20,
        ))

    def _add_coptic_holidays(self, y: int):
        # Coptic Christmas: Jan 7
        self._events.append(CalendarEvent(
            name_en="Coptic Christmas", name_ar="عيد الميلاد المجيد",
            start=date(y, 1, 7), end=date(y, 1, 7),
            category="coptic", affects="christian", mood_modifier=0.30,
        ))

        # Coptic Easter: variable — approximate using Western Easter offset
        # Coptic Easter is typically 1-5 weeks after Western Easter
        easter = _western_easter(y)
        coptic_easter = easter + timedelta(days=7)  # rough; TODO: use proper algorithm
        self._events.append(CalendarEvent(
            name_en="Coptic Easter", name_ar="عيد القيامة المجيد",
            start=coptic_easter, end=coptic_easter + timedelta(days=1),
            category="coptic", affects="christian", mood_modifier=0.30,
        ))

        # Sham el-Nessim (day after Coptic Easter — national, all Egyptians)
        self._events.append(CalendarEvent(
            name_en="Sham el-Nessim", name_ar="شم النسيم",
            start=coptic_easter + timedelta(days=1), end=coptic_easter + timedelta(days=1),
            category="national", affects="all", mood_modifier=0.20,
        ))

    def _add_school_calendar(self, y: int):
        # Egyptian school year (approximate)
        # First semester: late September → mid January
        # Mid-year break: ~2 weeks January
        # Second semester: early February → mid June
        # Summer break: mid June → late September

        self._events.append(CalendarEvent(
            name_en="First semester start", name_ar="بداية الترم الأول",
            start=date(y, 9, 21), end=date(y, 9, 21),
            category="school", affects="students",
        ))

        # Mid-year exams
        self._events.append(CalendarEvent(
            name_en="Mid-year exams", name_ar="امتحانات نصف العام",
            start=date(y, 1, 10), end=date(y, 1, 25),
            category="school", affects="students", mood_modifier=-0.20,
        ))

        # Final exams
        self._events.append(CalendarEvent(
            name_en="Final exams", name_ar="امتحانات آخر العام",
            start=date(y, 5, 15), end=date(y, 6, 10),
            category="school", affects="students", mood_modifier=-0.25,
        ))

        # Thanaweya Amma (secondary school final — extremely high-stress national event)
        self._events.append(CalendarEvent(
            name_en="Thanaweya Amma exams", name_ar="امتحانات الثانوية العامة",
            start=date(y, 6, 10), end=date(y, 7, 15),
            category="school", affects="thanaweya_families", mood_modifier=-0.40,
        ))

        # Summer break
        self._events.append(CalendarEvent(
            name_en="Summer break", name_ar="الإجازة الصيفية",
            start=date(y, 6, 15), end=date(y, 9, 20),
            category="school", affects="students", mood_modifier=0.15,
        ))

    def _add_football_season(self, y: int):
        # Egyptian Premier League season: roughly August → May
        self._events.append(CalendarEvent(
            name_en="EPL Season", name_ar="موسم الدوري المصري",
            start=date(y, 8, 15), end=date(y + 1, 5, 30) if True else date(y, 5, 30),
            category="football", affects="football_fans",
        ))

        # CAF Champions League group stage: roughly Feb-May, knockout Sep-Nov
        self._events.append(CalendarEvent(
            name_en="CAF CL Group Stage", name_ar="دوري أبطال أفريقيا — مجموعات",
            start=date(y, 2, 1), end=date(y, 5, 31),
            category="football", affects="football_fans:ahly,zamalek",
        ))

    def _add_seasonal_rhythms(self, y: int):
        # Khamsin season (hot dust winds): March-May
        self._events.append(CalendarEvent(
            name_en="Khamsin season", name_ar="موسم الخماسين",
            start=date(y, 3, 1), end=date(y, 5, 31),
            category="seasonal", mood_modifier=-0.05,
        ))

        # Peak summer heat: June-August
        self._events.append(CalendarEvent(
            name_en="Peak summer", name_ar="ذروة الصيف",
            start=date(y, 6, 1), end=date(y, 8, 31),
            category="seasonal", mood_modifier=-0.08,
        ))

        # North Coast season (upper-middle+ exodus): July-August
        self._events.append(CalendarEvent(
            name_en="North Coast season", name_ar="موسم الساحل",
            start=date(y, 7, 1), end=date(y, 8, 31),
            category="seasonal", affects="upper_middle_urban", mood_modifier=0.20,
        ))

        # Wedding season: May-June, September-October
        for label, start_m, end_m in [("spring", 5, 6), ("autumn", 9, 10)]:
            self._events.append(CalendarEvent(
                name_en=f"Wedding season ({label})", name_ar=f"موسم الأفراح ({label})",
                start=date(y, start_m, 1), end=date(y, end_m, 28),
                category="seasonal", mood_modifier=0.05,
            ))

    # ── Query API ────────────────────────────────────────────────────────────

    def events_on(self, d: date) -> list[CalendarEvent]:
        """All events active on a given date."""
        return [e for e in self._events if e.start <= d <= e.end]

    def is_holiday(self, d: date) -> bool:
        """True if date is an official holiday (national, Islamic, or Coptic)."""
        return any(
            e.category in ("national", "islamic", "coptic")
            and e.start <= d <= e.end
            and e.name_en not in ("Ramadan", "Khamsin season", "Peak summer")
            for e in self._events
        )

    def is_ramadan(self, d: date) -> bool:
        return any(e.name_en == "Ramadan" and e.start <= d <= e.end for e in self._events)

    def season_modifiers(self, d: date) -> dict[str, float]:
        """Return mood modifiers from all active seasonal/calendar events."""
        mods: dict[str, float] = {}
        for e in self.events_on(d):
            if e.mood_modifier != 0:
                key = e.affects if e.affects != "all" else "all"
                mods[key] = mods.get(key, 0) + e.mood_modifier
        return mods

    def day_context(self, d: date) -> dict:
        """Full context dict for a given day — used by daily digest composer."""
        events = self.events_on(d)
        return {
            "date": d.isoformat(),
            "weekday": d.strftime("%A"),
            "is_friday": d.weekday() == 4,
            "is_holiday": self.is_holiday(d),
            "is_ramadan": self.is_ramadan(d),
            "active_events": [
                {"name_ar": e.name_ar, "name_en": e.name_en,
                 "category": e.category, "affects": e.affects}
                for e in events
            ],
            "mood_modifiers": self.season_modifiers(d),
        }

    def all_events(self) -> list[CalendarEvent]:
        """All events in the calendar, sorted by start date."""
        return sorted(self._events, key=lambda e: e.start)


def _western_easter(year: int) -> date:
    """Compute Western Easter using the Anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)
