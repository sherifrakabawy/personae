# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Egyptian news RSS backfill — historical headlines from trusted sources.

For current/recent data: pulls directly from RSS feeds (same as topic_pool).
For historical data: uses Wayback Machine CDX API to find archived snapshots
of the RSS feeds, then parses them.

Sources (from feeds.json):
  - Youm7, Al-Masry Al-Youm, Masrawy, Ahram, Sada ElBalad, Dostor, Shorouk
  - BBC Arabic, Sky Arabic, Egypt Independent
  - FilGoal (sports), ElCinema (entertainment)
  - Youm7 section feeds: sports, economy, arts/TV, accidents, regional

Wayback Machine CDX API: free, no key, full historical snapshots.

Usage:
    python -m packages.world_corpus.scrapers.news_rss --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import re
from datetime import date, timedelta
from typing import Optional

from ..schema import NewsEvent, raw_path

logger = logging.getLogger(__name__)

_HTML_RE = re.compile(r"<[^>]+>")

# Load feeds from the same config the live world feed uses
_FEEDS_FILE = pathlib.Path(__file__).parents[3] / "packages" / "topic_pool" / "feeds.json"

_CATEGORY_MAP = {
    "sports": "sports",
    "football": "sports",
    "economic": "economic",
    "politics": "political",
    "opinion": "political",
    "entertainment": "entertainment",
    "celebrity": "entertainment",
    "tv": "entertainment",
    "movies": "entertainment",
    "security": "security",
    "regional": "regional",
    "world": "general",
    "general": "general",
    "news": "general",
    "upper_egypt": "regional",
    "alex": "regional",
    "delta": "regional",
}

_CATEGORY_KEYWORDS = {
    "political":      ["حكومة", "وزير", "رئيس", "برلمان", "سياسة", "انتخاب"],
    "economic":       ["اقتصاد", "أسعار", "دولار", "جنيه", "تضخم", "بنزين", "غلاء"],
    "security":       ["أمن", "شرطة", "جيش", "حادث", "اعتقال"],
    "sports":         ["كرة", "مباراة", "دوري", "أهلي", "زمالك", "منتخب"],
    "entertainment":  ["فيلم", "مسلسل", "فنان", "أغنية", "رمضان مسلسل", "سينما"],
    "religious":      ["أزهر", "كنيسة", "فتوى", "رمضان", "عيد"],
}


def _classify(title: str, feed_tags: list[str]) -> str:
    """Classify using feed tags first, then keyword fallback."""
    for tag in feed_tags:
        if tag in _CATEGORY_MAP:
            return _CATEGORY_MAP[tag]
    title_lower = title.lower()
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in title_lower for kw in keywords):
            return cat
    return "general"


def _load_feeds(country: str = "eg") -> list[dict]:
    """Load feed configs from feeds.json."""
    if not _FEEDS_FILE.exists():
        logger.warning("feeds.json not found at %s", _FEEDS_FILE)
        return []
    with open(_FEEDS_FILE, encoding="utf-8") as f:
        all_feeds = json.load(f)
    return all_feeds.get(country, []) + all_feeds.get("default", [])


# ── Current RSS pull ─────────────────────────────────────────────────────────

async def _fetch_rss_current(feed: dict, max_items: int = 20) -> list[NewsEvent]:
    """Fetch current RSS feed entries."""
    try:
        import feedparser
    except ImportError:
        raise ImportError("feedparser required: pip install feedparser")

    import asyncio

    url = feed["url"]
    name = feed.get("name", url)
    tags = feed.get("tags", [])
    language = feed.get("language", "ar")

    try:
        loop = asyncio.get_event_loop()
        try:
            parsed = await asyncio.wait_for(
                loop.run_in_executor(
                    None, lambda: feedparser.parse(url, request_headers={"User-Agent": "PersonaeBot/1.0"})
                ),
                timeout=10.0,
            )
        except asyncio.TimeoutError:
            return []

        events = []
        for entry in parsed.entries[:max_items]:
            title = _HTML_RE.sub("", entry.get("title", "")).strip()
            if not title:
                continue
            summary = _HTML_RE.sub("", entry.get("summary", "") or entry.get("description", ""))[:500]

            events.append(NewsEvent(
                headline_raw=title,
                summary_raw=summary,
                category=_classify(title, tags),
                source=f"rss:{name}",
                source_url=entry.get("link", ""),
                language=language,
            ))

        return events
    except Exception as exc:
        logger.debug("RSS feed %s failed: %s", name, exc)
        return []


# ── Wayback Machine historical pull ──────────────────────────────────────────

async def _fetch_wayback_snapshots(url: str, year: int, month: int) -> list[str]:
    """Find Wayback Machine snapshots of a URL for a given month."""
    import httpx

    cdx_url = "https://web.archive.org/cdx/search/cdx"
    from_ts = f"{year}{month:02d}01"
    to_ts = f"{year}{month:02d}31"

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(cdx_url, params={
                "url": url,
                "output": "json",
                "from": from_ts,
                "to": to_ts,
                "limit": 5,  # max 5 snapshots per month per feed
                "filter": "statuscode:200",
                "fl": "timestamp,original",
            })
            if resp.status_code != 200:
                return []
            data = resp.json()
            if len(data) <= 1:  # first row is header
                return []
            # Return wayback URLs
            return [f"https://web.archive.org/web/{row[0]}/{row[1]}" for row in data[1:]]
    except Exception as exc:
        logger.debug("Wayback CDX failed for %s: %s", url[:50], exc)
        return []


async def _fetch_wayback_rss(wayback_url: str, feed_name: str, feed_tags: list[str], language: str) -> list[NewsEvent]:
    """Fetch and parse a Wayback Machine snapshot of an RSS feed."""
    try:
        import feedparser
        import httpx

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(wayback_url, headers={"User-Agent": "PersonaeBot/1.0"})
            if resp.status_code != 200:
                return []

        parsed = feedparser.parse(resp.text)
        events = []
        for entry in parsed.entries[:20]:
            title = _HTML_RE.sub("", entry.get("title", "")).strip()
            if not title:
                continue
            summary = _HTML_RE.sub("", entry.get("summary", "") or "")[:500]

            events.append(NewsEvent(
                headline_raw=title,
                summary_raw=summary,
                category=_classify(title, feed_tags),
                source=f"wayback:{feed_name}",
                source_url=entry.get("link", ""),
                language=language,
            ))

        return events
    except Exception as exc:
        logger.debug("Wayback RSS parse failed: %s", exc)
        return []


# ── Main backfill ────────────────────────────────────────────────────────────

async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """Backfill one month of Egyptian news from RSS + Wayback."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{year}-{month:02d}.jsonl"

    if out_file.exists():
        logger.info("Already exists: %s — skipping", out_file)
        return {"skipped": True}

    feeds = _load_feeds("eg")
    all_events: list[NewsEvent] = []
    seen_titles: set[str] = set()

    now = date.today()
    target_end = date(year, month + 1, 1) if month < 12 else date(year + 1, 1, 1)
    is_current = target_end >= now

    for feed in feeds:
        name = feed.get("name", "?")
        tags = feed.get("tags", [])
        language = feed.get("language", "ar")

        if is_current:
            # Current month — pull live RSS
            events = await _fetch_rss_current(feed, max_items=20)
        else:
            # Historical — try Wayback Machine
            snapshots = await _fetch_wayback_snapshots(feed["url"], year, month)
            events = []
            for wb_url in snapshots[:2]:  # max 2 snapshots per feed
                wb_events = await _fetch_wayback_rss(wb_url, name, tags, language)
                events.extend(wb_events)
                await asyncio.sleep(1)  # be polite to Wayback

        # Deduplicate
        for e in events:
            if e.headline_raw not in seen_titles:
                seen_titles.add(e.headline_raw)
                all_events.append(e)

        await asyncio.sleep(0.5)

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for e in all_events:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")

    # Stats by category
    cats = {}
    for e in all_events:
        cats[e.category] = cats.get(e.category, 0) + 1

    logger.info("News RSS %04d-%02d: %d events %s", year, month, len(all_events), cats)
    return {"events": len(all_events), "categories": cats}


async def backfill_year(year: int):
    output_dir = raw_path("news_rss", year)
    for month in range(1, 13):
        await backfill_month(year, month, output_dir)
        await asyncio.sleep(2)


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
        asyncio.run(backfill_month(args.year, args.month, raw_path("news_rss", args.year)))
    else:
        asyncio.run(backfill_year(args.year))
