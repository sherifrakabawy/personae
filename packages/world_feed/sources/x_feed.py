# SPDX-License-Identifier: AGPL-3.0-or-later
"""
X (Twitter) feed source — trending topics with geo-tagging for Egypt.

Supports two backends:
  1. X API v2 (requires Bearer Token — set X_BEARER_TOKEN env var)
  2. Apify Twitter scraper (requires APIFY_API_TOKEN — fallback)

Features:
  - National trending topics (WOEID 23424802 = Egypt)
  - Key accounts tracker (political/media figures)
  - Geo-tagged posts for regional localization
  - Arabic hashtag normalization
"""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

_X_BEARER = os.environ.get("X_BEARER_TOKEN", "")
_APIFY_TOKEN = os.environ.get("APIFY_API_TOKEN", "")

# Egypt WOEID for X trends API
_EGYPT_WOEID = 23424802

# Key Egyptian accounts to track (politics, media, sports, religion)
KEY_ACCOUNTS = [
    # News
    "AlMasryAlYoum", "youaborel3ela", "Aborel3ela", "BBCArabic",
    "AlAhram", "MasrAwy", "SkyNewsArabia_B",
    # Sports
    "AlAhly", "ZSCOfficial", "EFA",
    # Government / Official
    "EgyptianPM",
    # Religion
    "AlAzhar", "CopticPope",
    # Popular commentators (examples)
    "AmrAdibProgram", "LameesMaged",
]

# ── Hashtag normalization ────────────────────────────────────────────────────

_ALEF_VARIANTS = re.compile(r'[أإآ]')
_TA_MARBUTA = re.compile(r'ة')
_ALEF_MAQSURA = re.compile(r'ى')


def normalize_hashtag(tag: str) -> str:
    """Normalize Arabic hashtag for deduplication."""
    tag = tag.lstrip("#").strip()
    tag = _ALEF_VARIANTS.sub("ا", tag)
    tag = _TA_MARBUTA.sub("ه", tag)
    tag = _ALEF_MAQSURA.sub("ي", tag)
    return tag.lower().replace("_", "").replace("-", "")


# ── Geo-region mapping for Egyptian cities ───────────────────────────────────

_GEO_REGIONS: dict[str, list[str]] = {
    "cairo":       ["Cairo", "القاهرة", "Giza", "الجيزة", "Heliopolis", "Maadi", "Nasr City"],
    "alex":        ["Alexandria", "الإسكندرية", "الاسكندرية"],
    "delta":       ["Mansoura", "المنصورة", "Tanta", "طنطا", "Zagazig", "الزقازيق", "Mahalla", "المحلة"],
    "canal":       ["Port Said", "بورسعيد", "Suez", "السويس", "Ismailia", "الإسماعيلية"],
    "upper_egypt": ["Minya", "المنيا", "Asyut", "أسيوط", "Sohag", "سوهاج", "Luxor", "الأقصر", "Aswan", "أسوان"],
    "frontier":    ["Sharm", "شرم", "Hurghada", "الغردقة", "Matrouh", "مطروح"],
}


def _geo_tag_from_text(text: str) -> list[str]:
    """Detect Egyptian regions mentioned in tweet text or user location."""
    regions = []
    text_lower = text.lower()
    for region, keywords in _GEO_REGIONS.items():
        if any(kw.lower() in text_lower for kw in keywords):
            regions.append(region)
    return regions


# ── X API v2 fetcher ─────────────────────────────────────────────────────────

async def _fetch_trends_api(bearer: str) -> list[dict]:
    """Fetch Egypt trending topics using X API v2."""
    import httpx

    trends: list[dict] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        # Get trending topics for Egypt
        resp = await client.get(
            f"https://api.twitter.com/1.1/trends/place.json",
            params={"id": _EGYPT_WOEID},
            headers={"Authorization": f"Bearer {bearer}"},
        )
        resp.raise_for_status()
        data = resp.json()

        if data and isinstance(data, list) and data[0].get("trends"):
            for trend in data[0]["trends"][:30]:
                name = trend.get("name", "")
                volume = trend.get("tweet_volume") or 0

                trends.append({
                    "title": name,
                    "summary": "",
                    "tags": [],
                    "relevance_score": min(volume / 10000, 1.0) if volume else 0.3,
                    "metrics": {
                        "tweet_count": volume,
                        "hashtags": [name] if name.startswith("#") else [],
                    },
                    "governorates": [],
                })

    return trends


async def _fetch_key_accounts_api(bearer: str) -> list[dict]:
    """Fetch recent posts from key Egyptian accounts."""
    import httpx

    topics: list[dict] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for username in KEY_ACCOUNTS[:20]:  # cap to avoid rate limit
            try:
                # Get user ID
                user_resp = await client.get(
                    f"https://api.twitter.com/2/users/by/username/{username}",
                    headers={"Authorization": f"Bearer {bearer}"},
                )
                if user_resp.status_code != 200:
                    continue
                user_id = user_resp.json().get("data", {}).get("id")
                if not user_id:
                    continue

                # Get recent tweets
                tweets_resp = await client.get(
                    f"https://api.twitter.com/2/users/{user_id}/tweets",
                    params={"max_results": 5, "tweet.fields": "public_metrics,geo,created_at"},
                    headers={"Authorization": f"Bearer {bearer}"},
                )
                if tweets_resp.status_code != 200:
                    continue

                for tweet in tweets_resp.json().get("data", []):
                    text = tweet.get("text", "")
                    metrics = tweet.get("public_metrics", {})
                    engagement = (metrics.get("like_count", 0) + metrics.get("retweet_count", 0) * 2
                                  + metrics.get("reply_count", 0))

                    if engagement < 100:  # skip low-engagement tweets
                        continue

                    regions = _geo_tag_from_text(text)
                    topics.append({
                        "title": text[:120],
                        "summary": text[:300],
                        "tags": [],
                        "relevance_score": min(engagement / 5000, 1.0),
                        "metrics": {
                            "tweet_count": 1,
                            "likes": metrics.get("like_count", 0),
                            "retweets": metrics.get("retweet_count", 0),
                            "replies": metrics.get("reply_count", 0),
                            "account": username,
                        },
                        "governorates": _regions_to_governorates(regions),
                    })

            except Exception as exc:
                logger.debug("Failed to fetch @%s: %s", username, exc)

    return topics


def _regions_to_governorates(regions: list[str]) -> list[str]:
    """Convert region names to governorate codes."""
    from ..schema import REGIONS
    govs = []
    for r in regions:
        govs.extend(REGIONS.get(r, []))
    return govs


# ── Public API ───────────────────────────────────────────────────────────────

async def fetch_x_trending(
    country: str = "eg",
    include_key_accounts: bool = True,
) -> list[dict]:
    """
    Fetch trending X topics for Egypt.

    Returns list of dicts with: title, summary, tags, relevance_score, metrics, governorates.
    """
    if country != "eg":
        logger.warning("X feed only supports Egypt currently")
        return []

    all_topics: list[dict] = []

    # Try X API v2
    if _X_BEARER:
        try:
            trends = await _fetch_trends_api(_X_BEARER)
            all_topics.extend(trends)
            logger.info("X API: %d trending topics", len(trends))

            if include_key_accounts:
                account_topics = await _fetch_key_accounts_api(_X_BEARER)
                all_topics.extend(account_topics)
                logger.info("X API: %d key account posts", len(account_topics))
        except Exception as exc:
            logger.warning("X API fetch failed: %s", exc)

    # Fallback: Apify scraper
    elif _APIFY_TOKEN:
        try:
            all_topics = await _fetch_via_apify(_APIFY_TOKEN)
        except Exception as exc:
            logger.warning("Apify X scraper failed: %s", exc)

    if not all_topics:
        logger.info("No X feed credentials available — skipping X topics")

    return all_topics


async def _fetch_via_apify(token: str) -> list[dict]:
    """Fallback: use Apify Twitter scraper."""
    import httpx

    topics: list[dict] = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Use Apify's Twitter Trending Scraper
        resp = await client.post(
            "https://api.apify.com/v2/acts/epctex~twitter-trend-scraper/runs",
            params={"token": token},
            json={"country": "egypt", "maxItems": 30},
        )
        resp.raise_for_status()
        run_id = resp.json().get("data", {}).get("id")
        if not run_id:
            return []

        # Wait for run to complete (simplified — production should poll)
        import asyncio
        await asyncio.sleep(10)

        dataset_resp = await client.get(
            f"https://api.apify.com/v2/acts/epctex~twitter-trend-scraper/runs/{run_id}/dataset/items",
            params={"token": token},
        )
        dataset_resp.raise_for_status()

        for item in dataset_resp.json():
            topics.append({
                "title": item.get("name", ""),
                "summary": "",
                "tags": [],
                "relevance_score": min((item.get("tweet_volume", 0) or 0) / 10000, 1.0),
                "metrics": {"tweet_count": item.get("tweet_volume", 0)},
                "governorates": [],
            })

    return topics
