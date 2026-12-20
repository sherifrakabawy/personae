# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Wikipedia Current Events backfill — structured daily events 2020-2026.

Scrapes https://en.wikipedia.org/wiki/Portal:Current_events
Filters for Egypt-related entries.
Free, no API key, no rate limits (just be polite).

Usage:
    python -m packages.world_corpus.scrapers.wikipedia_events --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import re
from datetime import date, timedelta

from ..schema import NewsEvent, raw_path

logger = logging.getLogger(__name__)

_EGYPT_KEYWORDS = [
    "egypt", "egyptian", "cairo", "alexandria", "suez", "sinai",
    "sisi", "al-azhar", "coptic", "nile", "aswan",
    "ahly", "zamalek",
    # Arabic transliterations that sometimes appear
    "morsi", "mubarak", "tahrir",
]


def _is_egypt_related(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in _EGYPT_KEYWORDS)


async def scrape_month(year: int, month: int) -> list[NewsEvent]:
    """Scrape Wikipedia Current Events for one month, filter Egypt."""
    import httpx

    events: list[NewsEvent] = []
    month_names = [
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]

    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)

    # Wikipedia Current Events uses a page per month
    url = f"https://en.wikipedia.org/wiki/Portal:Current_events/{month_names[month]}_{year}"

    async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "PersonaeBot/1.0 (research; contact@personae.dev)"}) as client:
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                logger.warning("Wikipedia page not found: %s", url)
                return events

            html = resp.text

            # Extract list items (events are in <li> tags)
            items = re.findall(r'<li>(.*?)</li>', html, re.DOTALL)

            for item in items:
                # Strip HTML tags
                text = re.sub(r'<[^>]+>', '', item).strip()
                text = re.sub(r'\s+', ' ', text)

                if not text or len(text) < 20:
                    continue

                if _is_egypt_related(text):
                    # Try to extract the date from surrounding context
                    # Wikipedia groups events by date headers
                    events.append(NewsEvent(
                        headline_raw=text[:300],
                        category="general",
                        source="wikipedia",
                        source_url=url,
                        language="en",
                    ))

        except Exception as exc:
            logger.warning("Wikipedia scrape failed for %s %d: %s", month_names[month], year, exc)

    logger.info("Wikipedia %04d-%02d: %d Egypt-related events", year, month, len(events))
    return events


async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{year}-{month:02d}.jsonl"

    if out_file.exists():
        logger.info("Already exists: %s — skipping", out_file)
        return {"skipped": True}

    events = await scrape_month(year, month)

    with open(out_file, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")

    return {"events": len(events)}


async def backfill_year(year: int):
    output_dir = raw_path("wikipedia", year)
    for month in range(1, 13):
        await backfill_month(year, month, output_dir)
        await asyncio.sleep(1)


async def backfill_range(start_year: int = 2020, end_year: int = 2026):
    for year in range(start_year, end_year + 1):
        await backfill_year(year)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    asyncio.run(backfill_year(args.year))
