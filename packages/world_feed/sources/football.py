# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Football results fetcher — Egyptian Premier League + African competitions.

Primary: API-Football (free tier: 100 requests/day).
Fallback: scrape FlashScore or Google Sports.

Key league IDs (API-Football):
  233 = Egyptian Premier League
  20  = CAF Champions League
  21  = CAF Confederation Cup
  1   = Africa Cup of Nations
"""
from __future__ import annotations

import logging
import os
from datetime import date

from ..schema import FootballMatch

logger = logging.getLogger(__name__)

_API_BASE = "https://v3.football.api-sports.io"

# Egyptian club name normalization (API names → canonical Arabic)
_CLUB_NAMES: dict[str, str] = {
    "al ahly":       "الأهلي",
    "al-ahly":       "الأهلي",
    "al ahly sc":    "الأهلي",
    "zamalek":       "الزمالك",
    "zamalek sc":    "الزمالك",
    "pyramids":      "بيراميدز",
    "pyramids fc":   "بيراميدز",
    "al masry":      "المصري",
    "al-masry":      "المصري",
    "ismaily":       "الإسماعيلي",
    "ismaily sc":    "الإسماعيلي",
    "enppi":         "إنبي",
    "future fc":     "فيوتشر",
    "al mokawloon":  "المقاولون العرب",
    "ceramica cleopatra": "سيراميكا",
    "national bank":  "البنك الأهلي",
    "el gaish":      "الجيش",
    "pharco":        "فاركو",
    "el gouna":      "الجونة",
    "smouha":        "سموحة",
    "ghazl el mahalla": "غزل المحلة",
    "zed fc":        "زد",
    "el dakhleya":   "الداخلية",
    "haras el hodoud": "حرس الحدود",
}

# League IDs to track
_LEAGUES = [233, 20, 21, 1]
_LEAGUE_NAMES = {233: "CSL", 20: "CAF_CL", 21: "CAF_CC", 1: "AFCON"}


def _normalize_club(name: str) -> str:
    """Normalize club name to Arabic canonical form."""
    key = name.lower().strip()
    return _CLUB_NAMES.get(key, name)


async def fetch_football(
    target_date: date | None = None,
    api_key: str | None = None,
) -> list[FootballMatch]:
    """
    Fetch Egyptian football matches for a given date.

    Args:
        target_date: Date to query (default: today).
        api_key:     API-Football key. Falls back to FOOTBALL_API_KEY env var.

    Returns:
        List of FootballMatch objects.
    """
    try:
        import httpx
    except ImportError:
        raise ImportError("httpx required: pip install httpx")

    api_key = api_key or os.environ.get("FOOTBALL_API_KEY", "")
    if not api_key:
        logger.warning("No FOOTBALL_API_KEY set — returning empty results")
        return []

    target_date = target_date or date.today()
    matches: list[FootballMatch] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        for league_id in _LEAGUES:
            try:
                resp = await client.get(
                    f"{_API_BASE}/fixtures",
                    params={"league": league_id, "season": target_date.year, "date": target_date.isoformat()},
                    headers={"x-apisports-key": api_key},
                )
                resp.raise_for_status()
                data = resp.json()

                for fixture in data.get("response", []):
                    teams = fixture.get("teams", {})
                    goals = fixture.get("goals", {})
                    status = fixture.get("fixture", {}).get("status", {}).get("short", "NS")

                    status_map = {"FT": "finished", "AET": "finished", "PEN": "finished",
                                  "1H": "live", "2H": "live", "HT": "live",
                                  "NS": "scheduled", "TBD": "scheduled"}

                    home = _normalize_club(teams.get("home", {}).get("name", "?"))
                    away = _normalize_club(teams.get("away", {}).get("name", "?"))

                    matches.append(FootballMatch(
                        date=target_date.isoformat(),
                        competition=_LEAGUE_NAMES.get(league_id, str(league_id)),
                        home_team=home,
                        away_team=away,
                        home_score=goals.get("home"),
                        away_score=goals.get("away"),
                        status=status_map.get(status, "scheduled"),
                    ))

            except Exception as exc:
                logger.warning("Football fetch failed for league %d: %s", league_id, exc)

    logger.info("Fetched %d football matches for %s", len(matches), target_date)
    return matches
