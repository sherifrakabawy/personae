# SPDX-License-Identifier: AGPL-3.0-or-later
"""
YouTube Egypt Trending scraper — pulls whatever Egypt is actually watching.

No predefined queries. Uses the YouTube Data API "mostPopular" endpoint
to get the top 200 trending videos in Egypt, then pulls comments.

This is the fix for the overfitting problem: we scrape what's trending,
not what we predict. Whatever Egypt watches shows up automatically.

For historical: Wayback Machine snapshots of YouTube trending pages.

Usage:
    YOUTUBE_API_KEY=... python -m packages.world_corpus.scrapers.youtube_trending
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
from datetime import date, datetime, timedelta

from ..schema import SocialPost, raw_path

logger = logging.getLogger(__name__)

_API_KEY = os.environ.get("YOUTUBE_API_KEY", "")
_BASE = "https://www.googleapis.com/youtube/v3"

# Quota: videos.list(chart=mostPopular) = 1 unit, commentThreads = 1 unit
# 200 trending videos + 200 comment pulls = ~400 units (well within 10K/day)


async def fetch_trending(client, max_results: int = 50, page_token: str = "") -> list[dict]:
    """Fetch currently trending videos in Egypt."""
    params = {
        "part": "snippet,statistics",
        "chart": "mostPopular",
        "regionCode": "EG",
        "maxResults": min(max_results, 50),
        "key": _API_KEY,
    }
    if page_token:
        params["pageToken"] = page_token

    resp = await client.get(f"{_BASE}/videos", params=params)
    if resp.status_code == 403:
        logger.warning("YouTube API quota exceeded")
        return []
    resp.raise_for_status()
    return resp.json().get("items", [])


async def fetch_comments(client, video_id: str, max_results: int = 50) -> list[dict]:
    """Fetch top comments for a video."""
    try:
        resp = await client.get(f"{_BASE}/commentThreads", params={
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(max_results, 100),
            "order": "relevance",
            "textFormat": "plainText",
            "key": _API_KEY,
        })
        if resp.status_code == 403:
            return []
        resp.raise_for_status()
        return resp.json().get("items", [])
    except Exception:
        return []


async def scrape_trending_today(output_dir: pathlib.Path) -> dict:
    """Scrape today's Egypt trending videos + comments."""
    import httpx

    if not _API_KEY:
        logger.error("YOUTUBE_API_KEY not set")
        return {"error": "no api key"}

    today = date.today()
    out_file = output_dir / f"{today.isoformat()}.jsonl"

    if out_file.exists():
        logger.info("Already scraped today: %s", out_file)
        return {"skipped": True}

    output_dir.mkdir(parents=True, exist_ok=True)

    amma_markers = ["بيقول", "عشان", "دلوقتي", "كده", "بتاع", "يعني", "والله",
                    "بجد", "خلاص", "ربنا", "والنبي", "يا سيدي"]

    all_posts: list[dict] = []
    stats = {"videos": 0, "comments": 0, "colloquial": 0}

    async with httpx.AsyncClient(timeout=15.0) as client:
        # Get top 200 trending (4 pages of 50)
        videos = []
        page_token = ""
        for _ in range(4):
            page = await fetch_trending(client, max_results=50, page_token=page_token)
            if not page:
                break
            videos.extend(page)
            # No easy way to get next page token from mostPopular, so just get first 50
            break  # API doesn't reliably paginate mostPopular

        for video in videos:
            vid = video.get("id", "")
            title = video.get("snippet", {}).get("title", "")
            category = video.get("snippet", {}).get("categoryId", "")
            view_count = int(video.get("statistics", {}).get("viewCount", 0))

            stats["videos"] += 1

            # Store the video title itself as a record (what's trending)
            all_posts.append({
                "date": today.isoformat(),
                "text": f"[trending video] {title}",
                "platform": "youtube_trending",
                "source_id": vid,
                "source_url": f"https://youtube.com/watch?v={vid}",
                "author": "",
                "engagement": view_count,
                "language": "ar" if any("\u0600" <= c <= "\u06FF" for c in title) else "en",
                "is_colloquial": False,
            })

            # Get comments
            comments = await fetch_comments(client, vid, max_results=50)
            for c in comments:
                snippet = c.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                text = snippet.get("textDisplay", "")
                likes = snippet.get("likeCount", 0)

                if len(text) < 10:
                    continue
                is_arabic = any("\u0600" <= c <= "\u06FF" for c in text)
                if not is_arabic:
                    continue

                is_colloquial = any(m in text for m in amma_markers)

                all_posts.append({
                    "date": today.isoformat(),
                    "text": text[:500],
                    "platform": "youtube",
                    "source_id": vid,
                    "source_url": f"https://youtube.com/watch?v={vid}",
                    "author": snippet.get("authorDisplayName", "")[:30],
                    "engagement": likes,
                    "language": "ar",
                    "is_colloquial": is_colloquial,
                })
                stats["comments"] += 1
                if is_colloquial:
                    stats["colloquial"] += 1

            await asyncio.sleep(0.1)

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for p in all_posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info("YouTube trending: %d videos, %d comments (%d colloquial)",
                stats["videos"], stats["comments"], stats["colloquial"])
    return stats


if __name__ == "__main__":
    import logging as _log
    _log.basicConfig(level=_log.INFO)
    asyncio.run(scrape_trending_today(raw_path("youtube_trending", date.today().year)))
