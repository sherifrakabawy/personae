# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Google Trends backfill — what Egyptians searched for, daily.

Uses pytrends (free, no key). Rate limit: ~1 req/sec.
Pulls daily trending searches for Egypt.

Usage:
    python -m packages.world_corpus.scrapers.google_trends --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import time
from datetime import date, timedelta

from ..schema import TrendingQuery, raw_path

logger = logging.getLogger(__name__)


def _fetch_daily_trends(target_date: date) -> list[TrendingQuery]:
    """Fetch trending searches for Egypt on a specific date."""
    try:
        from pytrends.request import TrendReq
    except ImportError:
        raise ImportError("pytrends required: pip install pytrends")

    pytrends = TrendReq(hl="ar-EG", tz=-120)  # Cairo UTC+2

    try:
        df = pytrends.trending_searches(pn="egypt")
        queries = []
        for _, row in df.iterrows():
            q = str(row.iloc[0]).strip()
            if q:
                queries.append(TrendingQuery(
                    query=q,
                    volume=0,  # trending_searches doesn't return volume
                    category="",
                ))
        return queries
    except Exception as exc:
        logger.warning("Google Trends failed for %s: %s", target_date, exc)
        return []


def _fetch_interest_over_time(queries: list[str], timeframe: str) -> dict[str, int]:
    """Fetch relative interest for specific queries over a timeframe."""
    try:
        from pytrends.request import TrendReq
    except ImportError:
        return {}

    pytrends = TrendReq(hl="ar-EG", tz=-120)

    try:
        pytrends.build_payload(queries[:5], geo="EG", timeframe=timeframe)
        df = pytrends.interest_over_time()
        if df.empty:
            return {}
        # Return average interest per query
        return {col: int(df[col].mean()) for col in df.columns if col != "isPartial"}
    except Exception as exc:
        logger.debug("Interest over time failed: %s", exc)
        return {}


def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """Backfill one month of Google Trends data."""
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

    # Fetch key Egyptian search topics for this month
    # Use interest_over_time for monthly granularity
    timeframe = f"{start.isoformat()} {end.isoformat()}"

    # Core topics to track interest for
    topic_groups = [
        ["الأهلي", "الزمالك", "الدوري المصري", "كأس مصر"],
        ["مسلسلات رمضان", "أفلام عيد", "نتفليكس", "شاهد"],
        ["سعر الدولار", "أسعار الذهب", "البنزين", "الخبز"],
        ["عمرو دياب", "تامر حسني", "محمد رمضان", "ويجز"],
        ["الثانوية العامة", "نتيجة", "تنسيق الجامعات"],
    ]

    all_queries = []
    for group in topic_groups:
        interest = _fetch_interest_over_time(group, timeframe)
        for query, volume in interest.items():
            all_queries.append(TrendingQuery(
                query=query,
                volume=volume,
            ))
        time.sleep(2)  # rate limit

    # Also get daily trending (current only — historical not available via pytrends)
    daily = _fetch_daily_trends(date.today())
    # Only useful for recent dates; for historical we rely on interest_over_time

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for q in all_queries:
            f.write(json.dumps({
                "date": start.isoformat(),
                "query": q.query,
                "volume": q.volume,
                "category": q.category,
            }, ensure_ascii=False) + "\n")

    logger.info("Google Trends %04d-%02d: %d queries", year, month, len(all_queries))
    return {"queries": len(all_queries)}


def backfill_year(year: int):
    """Backfill a full year."""
    output_dir = raw_path("google_trends", year)
    for month in range(1, 13):
        backfill_month(year, month, output_dir)
        time.sleep(5)  # be gentle


def backfill_range(start_year: int = 2020, end_year: int = 2026):
    """Backfill multiple years."""
    for year in range(start_year, end_year + 1):
        backfill_year(year)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.month:
        backfill_month(args.year, args.month, raw_path("google_trends", args.year))
    else:
        backfill_year(args.year)
