# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Reddit backfill — r/Egypt and r/Arabs historical posts + comments.

Uses Pullpush (Pushshift successor) for historical data.
API: https://api.pullpush.io (free, no key, rate limited)

r/Egypt has ~300K members with active discussions in both Arabic and English.

Usage:
    python -m packages.world_corpus.scrapers.reddit --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
from datetime import date, datetime, timedelta

from ..schema import SocialPost, raw_path

logger = logging.getLogger(__name__)

_PULLPUSH_API = "https://api.pullpush.io"

SUBREDDITS = ["Egypt", "arabs", "ExEgypt"]

amma_markers = ["بيقول", "عشان", "دلوقتي", "كده", "بتاع", "يعني", "والله",
                "بجد", "خلاص", "ربنا", "والنبي", "يا سيدي"]


async def _fetch_posts(client, subreddit: str, after: int, before: int, limit: int = 100) -> list[dict]:
    """Fetch posts from Pullpush."""
    try:
        resp = await client.get(
            f"{_PULLPUSH_API}/reddit/search/submission",
            params={
                "subreddit": subreddit,
                "after": after,
                "before": before,
                "size": limit,
                "sort": "score",
                "sort_type": "desc",
            },
        )
        if resp.status_code == 429:
            await asyncio.sleep(30)
            resp = await client.get(
                f"{_PULLPUSH_API}/reddit/search/submission",
                params={"subreddit": subreddit, "after": after, "before": before, "size": limit},
            )
        resp.raise_for_status()
        return resp.json().get("data", [])
    except Exception as exc:
        logger.warning("Reddit posts fetch failed: %s", exc)
        return []


async def _fetch_comments(client, subreddit: str, after: int, before: int, limit: int = 500) -> list[dict]:
    """Fetch comments from Pullpush."""
    try:
        resp = await client.get(
            f"{_PULLPUSH_API}/reddit/search/comment",
            params={
                "subreddit": subreddit,
                "after": after,
                "before": before,
                "size": limit,
                "sort": "score",
                "sort_type": "desc",
            },
        )
        if resp.status_code == 429:
            await asyncio.sleep(30)
            return []
        resp.raise_for_status()
        return resp.json().get("data", [])
    except Exception as exc:
        logger.warning("Reddit comments fetch failed: %s", exc)
        return []


def _to_social_post(item: dict, is_comment: bool = False) -> SocialPost:
    text = item.get("body" if is_comment else "selftext", "") or item.get("title", "")
    score = item.get("score", 0)
    author = item.get("author", "")[:30]
    created = datetime.utcfromtimestamp(item.get("created_utc", 0))
    permalink = item.get("permalink", "")
    subreddit = item.get("subreddit", "")

    is_arabic = any("\u0600" <= c <= "\u06FF" for c in text)
    is_colloquial = any(m in text for m in amma_markers)

    return SocialPost(
        text=text[:2000],
        platform="reddit",
        source_id=item.get("id", ""),
        source_url=f"https://reddit.com{permalink}" if permalink else "",
        author=author,
        engagement=score,
        language="ar" if is_arabic else "en",
        is_colloquial=is_colloquial,
    )


async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """Backfill one month of Reddit data."""
    import httpx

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

    after_ts = int(datetime.combine(start, datetime.min.time()).timestamp())
    before_ts = int(datetime.combine(end, datetime.max.time()).timestamp())

    all_posts: list[dict] = []
    stats = {"posts": 0, "comments": 0}

    async with httpx.AsyncClient(timeout=30.0) as client:
        for subreddit in SUBREDDITS:
            # Posts
            posts = await _fetch_posts(client, subreddit, after_ts, before_ts)
            for p in posts:
                sp = _to_social_post(p, is_comment=False)
                if len(sp.text) > 10:
                    all_posts.append({
                        "date": datetime.utcfromtimestamp(p.get("created_utc", 0)).strftime("%Y-%m-%d"),
                        **sp.__dict__,
                    })
                    stats["posts"] += 1

            await asyncio.sleep(2)

            # Comments
            comments = await _fetch_comments(client, subreddit, after_ts, before_ts)
            for c in comments:
                sp = _to_social_post(c, is_comment=True)
                if len(sp.text) > 10:
                    all_posts.append({
                        "date": datetime.utcfromtimestamp(c.get("created_utc", 0)).strftime("%Y-%m-%d"),
                        **sp.__dict__,
                    })
                    stats["comments"] += 1

            await asyncio.sleep(2)

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for p in all_posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info("Reddit %04d-%02d: %d posts, %d comments", year, month, stats["posts"], stats["comments"])
    return stats


async def backfill_year(year: int):
    output_dir = raw_path("reddit", year)
    for month in range(1, 13):
        await backfill_month(year, month, output_dir)
        await asyncio.sleep(3)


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
        asyncio.run(backfill_month(args.year, args.month, raw_path("reddit", args.year)))
    else:
        asyncio.run(backfill_year(args.year))
