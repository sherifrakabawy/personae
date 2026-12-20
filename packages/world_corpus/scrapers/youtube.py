# SPDX-License-Identifier: AGPL-3.0-or-later
"""
YouTube backfill scraper — Egyptian trending videos + comments.

Uses YouTube Data API v3 (free, 10K quota units/day).
Quota cost: search=100, videos.list=1, commentThreads.list=1

Strategy:
  - Search for top Egyptian videos per category per month
  - Pull top 100 comments per video
  - Comments are the gold: real Egyptian colloquial reactions to current events

Categories we track:
  - Football: الأهلي, الزمالك, الدوري المصري
  - Entertainment: مسلسلات رمضان, أفلام مصرية, مهرجانات
  - News/Politics: مصر أخبار, الحكومة المصرية
  - Religion: خطبة الجمعة, رمضان
  - Music: عمرو دياب, تامر حسني, ويجز, مهرجانات

Usage:
    YOUTUBE_API_KEY=... python -m packages.world_corpus.scrapers.youtube --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
from datetime import date, datetime, timedelta
from typing import Optional

from ..schema import SocialPost, raw_path

logger = logging.getLogger(__name__)

_API_KEY = os.environ.get("YOUTUBE_API_KEY", "")
_BASE = "https://www.googleapis.com/youtube/v3"

# Search queries for Egyptian content
SEARCH_QUERIES = [
    # Football
    "الأهلي", "الزمالك", "الدوري المصري", "مباراة مصر",
    # Entertainment
    "مسلسلات رمضان", "فيلم مصري جديد", "مهرجانات شعبية",
    "محمد رمضان", "أحمد حلمي", "عمرو دياب",
    # News
    "أخبار مصر", "الحكومة المصرية", "أسعار مصر",
    # Religion
    "خطبة الجمعة مصر", "رمضان مصر",
    # Social
    "مصر النهارده", "الشارع المصري", "حال مصر",
    # Music
    "ويجز", "حسن شاكوش", "تامر حسني جديد", "كايروكي",
]

# Quota management: search=100 units, commentThreads=1 unit
# 10K units/day → ~95 searches + ~500 comment pulls per day
_MAX_SEARCHES_PER_DAY = 80
_MAX_COMMENTS_PER_DAY = 500
_COMMENTS_PER_VIDEO = 100


async def _api_get(client, endpoint: str, params: dict) -> dict:
    """Make a YouTube API request."""
    params["key"] = _API_KEY
    resp = await client.get(f"{_BASE}/{endpoint}", params=params)
    if resp.status_code == 403:
        logger.warning("YouTube API quota exceeded")
        return {}
    resp.raise_for_status()
    return resp.json()


async def search_videos(
    client,
    query: str,
    published_after: date,
    published_before: date,
    max_results: int = 10,
) -> list[dict]:
    """Search for Egyptian videos in a date range."""
    data = await _api_get(client, "search", {
        "part": "snippet",
        "q": query,
        "type": "video",
        "regionCode": "EG",
        "relevanceLanguage": "ar",
        "publishedAfter": f"{published_after.isoformat()}T00:00:00Z",
        "publishedBefore": f"{published_before.isoformat()}T23:59:59Z",
        "maxResults": max_results,
        "order": "viewCount",
    })
    return data.get("items", [])


async def get_video_details(client, video_ids: list[str]) -> list[dict]:
    """Get view counts and details for videos."""
    if not video_ids:
        return []
    data = await _api_get(client, "videos", {
        "part": "statistics,snippet",
        "id": ",".join(video_ids),
    })
    return data.get("items", [])


async def get_comments(client, video_id: str, max_results: int = 100) -> list[dict]:
    """Get top comments for a video."""
    try:
        data = await _api_get(client, "commentThreads", {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(max_results, 100),
            "order": "relevance",
            "textFormat": "plainText",
        })
        return data.get("items", [])
    except Exception as exc:
        logger.debug("Comments disabled for %s: %s", video_id, exc)
        return []


def _comment_to_social_post(item: dict, video_id: str) -> SocialPost:
    """Convert a YouTube comment to a SocialPost."""
    snippet = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
    text = snippet.get("textDisplay", "")
    likes = snippet.get("likeCount", 0)
    author = snippet.get("authorDisplayName", "")

    # Detect if text is likely Egyptian colloquial
    amma_markers = ["بيقول", "عشان", "دلوقتي", "كده", "بتاع", "يعني", "والله",
                    "بجد", "خلاص", "ربنا", "الحمد", "والنبي", "يا سيدي"]
    is_colloquial = any(m in text for m in amma_markers)

    return SocialPost(
        text=text,
        platform="youtube",
        source_id=video_id,
        source_url=f"https://youtube.com/watch?v={video_id}",
        author=author[:30],  # truncate for privacy
        engagement=likes,
        language="ar" if any("\u0600" <= c <= "\u06FF" for c in text) else "en",
        is_colloquial=is_colloquial,
    )


async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """
    Backfill one month of Egyptian YouTube data.

    Returns stats dict.
    """
    import httpx

    if not _API_KEY:
        logger.error("YOUTUBE_API_KEY not set")
        return {"error": "no api key"}

    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)

    logger.info("Backfilling YouTube %04d-%02d (%s to %s)", year, month, start, end)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{year}-{month:02d}.jsonl"

    if out_file.exists():
        logger.info("Already exists: %s — skipping", out_file)
        return {"skipped": True}

    stats = {"videos": 0, "comments": 0, "colloquial_comments": 0}
    all_posts: list[dict] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        # Search across our query set
        search_count = 0
        video_ids_seen: set[str] = set()

        for query in SEARCH_QUERIES:
            if search_count >= _MAX_SEARCHES_PER_DAY:
                break

            videos = await search_videos(client, query, start, end, max_results=5)
            search_count += 1

            for v in videos:
                vid = v.get("id", {}).get("videoId", "")
                if not vid or vid in video_ids_seen:
                    continue
                video_ids_seen.add(vid)
                stats["videos"] += 1

                # Get comments
                comments = await get_comments(client, vid, max_results=_COMMENTS_PER_VIDEO)

                for c in comments:
                    post = _comment_to_social_post(c, vid)
                    if post.language == "ar" and len(post.text) > 10:
                        all_posts.append({
                            "date": start.isoformat(),  # approximate to month start
                            **post.__dict__,
                        })
                        stats["comments"] += 1
                        if post.is_colloquial:
                            stats["colloquial_comments"] += 1

                # Rate limit
                await asyncio.sleep(0.1)

    # Write to JSONL
    with open(out_file, "w", encoding="utf-8") as f:
        for p in all_posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info("YouTube %04d-%02d: %d videos, %d comments (%d colloquial)",
                year, month, stats["videos"], stats["comments"], stats["colloquial_comments"])
    return stats


async def backfill_year(year: int):
    """Backfill a full year of YouTube data."""
    output_dir = raw_path("youtube", year)
    for month in range(1, 13):
        stats = await backfill_month(year, month, output_dir)
        if stats.get("skipped"):
            continue
        # If we got 0 comments, quota is likely exhausted — stop for today
        if stats.get("comments", 0) == 0 and not stats.get("skipped"):
            logger.warning("YouTube quota exhausted — stopping. Will resume on next run.")
            return  # exit early, re-run tomorrow picks up where we left off
        await asyncio.sleep(1)


async def backfill_range(start_year: int = 2020, end_year: int = 2026):
    """Backfill multiple years."""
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
        asyncio.run(backfill_month(args.year, args.month, raw_path("youtube", args.year)))
    else:
        asyncio.run(backfill_year(args.year))
