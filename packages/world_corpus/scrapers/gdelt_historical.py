# SPDX-License-Identifier: AGPL-3.0-or-later
"""
GDELT historical backfill — Egyptian news events 2020-2026.

Uses GDELT DOC 2.0 API (free, no key).
Rate limit: ~1 req/sec, backs off on 429.

Usage:
    python -m packages.world_corpus.scrapers.gdelt_historical --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
from datetime import date, timedelta

from ..schema import NewsEvent, raw_path

logger = logging.getLogger(__name__)

_API = "https://api.gdeltproject.org/api/v2/doc/doc"

# Search terms covering major Egyptian topics
_QUERIES = [
    "مصر",
    "القاهرة",
    "الحكومة المصرية",
    "الجيش المصري",
    "الأزهر",
    "الأهلي الزمالك",
    "رمضان مصر",
    "الدولار مصر",
    "Egypt government",
    "Egypt economy",
    "Cairo",
    "Egyptian military",
    "Sisi",
]

_CATEGORY_KEYWORDS = {
    "political":      ["حكومة", "وزير", "رئيس", "برلمان", "سياسة", "government", "minister", "Sisi"],
    "economic":       ["اقتصاد", "أسعار", "دولار", "جنيه", "تضخم", "economy", "inflation", "EGP"],
    "security":       ["أمن", "شرطة", "جيش", "إرهاب", "military", "police", "attack"],
    "religious":      ["أزهر", "كنيسة", "رمضان", "فتوى", "Azhar", "mosque", "Ramadan"],
    "sports":         ["كرة", "دوري", "أهلي", "زمالك", "football", "league", "Ahly"],
    "entertainment":  ["فيلم", "مسلسل", "فنان", "movie", "series", "celebrity"],
}


def _classify(title: str) -> str:
    title_lower = title.lower()
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw.lower() in title_lower for kw in keywords):
            return cat
    return "general"


async def backfill_week(
    start_date: date,
    output_dir: pathlib.Path,
) -> list[NewsEvent]:
    """Fetch one week of GDELT data for Egypt."""
    import httpx

    end_date = start_date + timedelta(days=6)
    events: list[NewsEvent] = []
    seen_titles: set[str] = set()

    async with httpx.AsyncClient(timeout=15.0) as client:
        for query in _QUERIES:
            params = {
                "query": query,
                "mode": "artlist",
                "maxrecords": 50,
                "startdatetime": start_date.strftime("%Y%m%d%H%M%S"),
                "enddatetime": end_date.strftime("%Y%m%d%H%M%S"),
                "format": "json",
                "sourcecountry": "EG",
            }

            try:
                resp = await client.get(_API, params=params)
                if resp.status_code == 429:
                    logger.warning("GDELT rate limited — waiting 60s")
                    await asyncio.sleep(60)
                    resp = await client.get(_API, params=params)

                if resp.status_code != 200:
                    continue

                data = resp.json()
                for article in data.get("articles", []):
                    title = (article.get("title") or "").strip()
                    if not title or title in seen_titles:
                        continue
                    seen_titles.add(title)

                    events.append(NewsEvent(
                        headline_raw=title,
                        category=_classify(title),
                        intensity=min((article.get("seencount", 1) or 1) / 50, 1.0),
                        source="gdelt",
                        source_url=article.get("url", ""),
                        language=article.get("language", "Arabic"),
                    ))

            except Exception as exc:
                logger.warning("GDELT failed for query '%s': %s", query[:20], exc)

            await asyncio.sleep(2)  # rate limit

    return events


async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """Backfill one month."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{year}-{month:02d}.jsonl"

    if out_file.exists():
        logger.info("Already exists: %s — skipping", out_file)
        return {"skipped": True}

    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)

    all_events: list[NewsEvent] = []

    # Process week by week
    current = start
    while current <= end:
        week_events = await backfill_week(current, output_dir)
        all_events.extend(week_events)
        current += timedelta(days=7)
        await asyncio.sleep(5)  # pause between weeks

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for e in all_events:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")

    logger.info("GDELT %04d-%02d: %d events", year, month, len(all_events))
    return {"events": len(all_events)}


async def backfill_year(year: int):
    output_dir = raw_path("gdelt", year)
    for month in range(1, 13):
        await backfill_month(year, month, output_dir)


async def backfill_range(start_year: int = 2020, end_year: int = 2026):
    for year in range(start_year, end_year + 1):
        await backfill_year(year)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.month:
        asyncio.run(backfill_month(args.year, args.month, raw_path("gdelt", args.year)))
    else:
        asyncio.run(backfill_year(args.year))
