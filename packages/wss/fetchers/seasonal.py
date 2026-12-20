# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Seasonal Context Provider.

Detects calendar-driven events (religious holidays, seasonal patterns, major
annual cycles) that materially shift consumer behaviour, mood, and survey
responses. Returns a short context block for injection into persona prompts.

Currently modelled:
  - Islamic calendar: Ramadan, Eid al-Fitr, Eid al-Adha, Muharram
  - Universal: end-of-year/festive season (Dec), back-to-school (Sep)

Ramadan effect on behaviour is especially significant for MENA countries —
spending patterns, sleep schedules, media consumption, charitable giving, and
social interactions all shift substantially.

Used by PromptBuilder as Layer 1c (shared across all personas, same country/date).
"""

from datetime import date, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# Ramadan date table (Gregorian equivalents, approximate)
# Source: Islamic Society of North America published dates + historical data
# ---------------------------------------------------------------------------
_RAMADAN_TABLE: list[tuple[date, date]] = [
    (date(2023, 3, 22), date(2023, 4, 20)),
    (date(2024, 3, 10), date(2024, 4, 8)),
    (date(2025, 3, 1),  date(2025, 3, 29)),
    (date(2026, 2, 17), date(2026, 3, 18)),
    (date(2027, 2, 6),  date(2027, 3, 7)),
    (date(2028, 1, 26), date(2028, 2, 23)),
    (date(2029, 1, 14), date(2029, 2, 12)),
    (date(2030, 1, 4),  date(2030, 2, 1)),
]

# Eid al-Fitr = day after Ramadan ends (approximate)
# Eid al-Adha: ~70 days after Eid al-Fitr each year
_EID_ADHA_TABLE: list[date] = [
    date(2023, 6, 27),
    date(2024, 6, 16),
    date(2025, 6, 6),
    date(2026, 5, 26),
    date(2027, 5, 16),
    date(2028, 5, 5),
    date(2029, 4, 24),
    date(2030, 4, 14),
]

# Countries where Islamic calendar events are highly behaviorally relevant
_ISLAMIC_CALENDAR_COUNTRIES = {
    "EG", "NG", "MA", "TN", "DZ", "SA", "AE", "KW", "QA", "BH", "OM",
    "JO", "LB", "IQ", "SY", "SD", "LY", "SO", "PK", "BD", "ID", "MY",
    "SN", "ML", "NE", "BF", "GN", "MR", "TD", "GH",  # GH: significant Muslim pop
    "KE",  # KE: ~11% Muslim but coastal/northeastern
}


def _days_until(target: date, today: date) -> int:
    return (target - today).days


def get_seasonal_context(
    country_iso: str,
    reference_date: Optional[date] = None,
) -> str:
    """
    Return a prompt block describing any active seasonal or calendar context
    relevant to this country and date. Returns empty string if no significant
    seasonal event is active or imminent (within 7 days) or recently ended
    (within 14 days).
    """
    today = reference_date or date.today()
    country = country_iso.upper()
    blocks: list[str] = []

    if country in _ISLAMIC_CALENDAR_COUNTRIES:
        islamic_block = _get_islamic_calendar_block(country, today)
        if islamic_block:
            blocks.append(islamic_block)

    universal_block = _get_universal_seasonal_block(today)
    if universal_block:
        blocks.append(universal_block)

    return "\n\n".join(blocks)


def _get_islamic_calendar_block(country: str, today: date) -> str:
    """
    Detect active/imminent Islamic calendar events and describe their
    behavioural implications.
    """
    lines: list[str] = []

    for ramadan_start, ramadan_end in _RAMADAN_TABLE:
        eid_fitr = ramadan_end + timedelta(days=1)
        eid_fitr_end = eid_fitr + timedelta(days=2)  # 3-day Eid celebration
        pre_ramadan_start = ramadan_start - timedelta(days=7)

        # Pre-Ramadan (preparation week)
        if pre_ramadan_start <= today < ramadan_start:
            days_to_ramadan = (ramadan_start - today).days
            lines = [
                f"Seasonal context — Islamic calendar:",
                f"  Ramadan begins in approximately {days_to_ramadan} day(s).",
                "  Pre-Ramadan shopping surge is underway: households are stocking food,",
                "  buying gifts, and preparing for the fasting month. Consumer spending on",
                "  food and household goods is elevated. Social invitations increasing.",
            ]
            break

        # During Ramadan
        if ramadan_start <= today <= ramadan_end:
            day_of_ramadan = (today - ramadan_start).days + 1
            remaining = (ramadan_end - today).days
            lines = [
                "Seasonal context — Ramadan (Islamic holy month of fasting):",
                f"  Day {day_of_ramadan} of Ramadan ({remaining} days remaining).",
                "  You are fasting from dawn to sunset. Your daily routine is restructured:",
                "  work productivity is reduced, sleep is shifted later, and social life",
                "  intensifies after iftar (sunset meal). Spending on food spikes — but",
                "  spending on entertainment, clothing, and charity (zakat/sadaqah) also",
                "  rises sharply. Financial decisions may be postponed or accelerated.",
                "  You are in a reflective, spiritually elevated mood.",
            ]
            # Last 10 nights — even more intensive
            if day_of_ramadan >= 20:
                lines.append(
                    "  You are in the last ten nights (including Laylat al-Qadr) — "
                    "the most spiritually significant period. Charitable giving peaks."
                )
            break

        # Eid al-Fitr window
        if eid_fitr <= today <= eid_fitr_end:
            lines = [
                "Seasonal context — Eid al-Fitr (end of Ramadan):",
                "  Eid celebrations are underway. Family gatherings, new clothing, gifts,",
                "  and feasting define the next 2–3 days. Spending is high and mood is",
                "  celebratory. Work and normal routines are suspended.",
            ]
            break

        # Post-Eid recovery (up to 2 weeks after)
        post_eid_end = eid_fitr + timedelta(days=14)
        if eid_fitr_end < today <= post_eid_end:
            days_since = (today - eid_fitr_end).days
            lines = [
                "Seasonal context — post-Ramadan / post-Eid:",
                f"  Ramadan and Eid al-Fitr ended {days_since + 3} days ago.",
                "  Life is returning to normal routines. There may be a post-Ramadan",
                "  financial hangover — elevated spending during Ramadan/Eid often",
                "  leads to tighter budgets in the weeks that follow.",
            ]
            break

    # Check Eid al-Adha
    if not lines:
        for eid_adha in _EID_ADHA_TABLE:
            eid_adha_end = eid_adha + timedelta(days=2)
            pre_adha = eid_adha - timedelta(days=5)

            if pre_adha <= today < eid_adha:
                days_to = (eid_adha - today).days
                lines = [
                    "Seasonal context — Eid al-Adha approaching:",
                    f"  Eid al-Adha (Feast of Sacrifice) is in {days_to} day(s).",
                    "  Households are purchasing livestock or arranging qurbani (sacrifice).",
                    "  Meat spending spikes. Family visits planned. Social mood is festive.",
                ]
                break
            elif eid_adha <= today <= eid_adha_end:
                lines = [
                    "Seasonal context — Eid al-Adha:",
                    "  Eid al-Adha celebrations are underway. Animal sacrifice, family",
                    "  gatherings, and charitable meat distribution define today's activity.",
                    "  Consumer spending on food/clothing is elevated. Mood is festive.",
                ]
                break

    if not lines:
        return ""

    return "\n".join(lines)


def _get_universal_seasonal_block(today: date) -> str:
    """
    Detect universal seasonal events (year-end festive period, back-to-school).
    """
    month, day = today.month, today.day

    # Year-end festive / planning season (Dec 15 – Jan 7)
    if (month == 12 and day >= 15) or (month == 1 and day <= 7):
        return (
            "Seasonal context — year-end period:\n"
            "  The end-of-year festive period affects spending and mood: gift buying,\n"
            "  family gatherings, and annual financial review are all heightened.\n"
            "  Many people are reflecting on the past year and planning for the next."
        )

    # Back-to-school (Sep)
    if month == 9 and day <= 20:
        return (
            "Seasonal context — back-to-school:\n"
            "  September back-to-school period: households with children face elevated\n"
            "  spending on school supplies, uniforms, and fees. Financial stress is\n"
            "  higher in households with multiple school-age children."
        )

    return ""
