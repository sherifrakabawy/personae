# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Twitter/X meme importer using the Twitter API v2.

Requires TWITTER_BEARER_TOKEN env var (free tier: 1 app/month, 500k tweets/month).

Searches for image tweets from known Egyptian meme accounts and hashtags.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

log = logging.getLogger(__name__)

_TWITTER_BASE = "https://api.twitter.com/2"

# Egyptian meme accounts and hashtags to search
EGYPT_SEARCH_QUERIES = [
    "from:egyptmeme has:images lang:ar",
    "from:memes_masry has:images",
    "#ميم_مصري has:images lang:ar",
    "#meme_masry has:images",
    "مصر funny has:images lang:ar",
    "مصريين مضحك has:images lang:ar",
]


async def fetch_twitter_memes(
    queries: Optional[list[str]] = None,
    max_results_per_query: int = 50,
    bearer_token: Optional[str] = None,
) -> list[dict]:
    """
    Search Twitter/X for Egyptian meme images and return manual-importer-schema entries.
    """
    token = bearer_token or os.getenv("TWITTER_BEARER_TOKEN")
    if not token:
        raise RuntimeError("TWITTER_BEARER_TOKEN environment variable not set")

    search_queries = queries or EGYPT_SEARCH_QUERIES
    headers = {"Authorization": f"Bearer {token}"}
    entries = []

    async with httpx.AsyncClient(timeout=60) as client:
        for query in search_queries:
            try:
                resp = await client.get(
                    f"{_TWITTER_BASE}/tweets/search/recent",
                    headers=headers,
                    params={
                        "query": query,
                        "max_results": min(max_results_per_query, 100),
                        "expansions": "attachments.media_keys,author_id",
                        "media.fields": "url,preview_image_url,public_metrics,type",
                        "tweet.fields": "public_metrics,author_id,created_at",
                    },
                )
                resp.raise_for_status()
                data = resp.json()

                # Build media_key → URL map
                media_map = {}
                for m in (data.get("includes") or {}).get("media") or []:
                    if m.get("type") == "photo" and m.get("url"):
                        media_map[m["media_key"]] = m["url"]

                for tweet in data.get("data") or []:
                    media_keys = (tweet.get("attachments") or {}).get("media_keys") or []
                    for mk in media_keys:
                        img_url = media_map.get(mk)
                        if not img_url:
                            continue
                        pm = tweet.get("public_metrics") or {}
                        entries.append({
                            "image_url": img_url,
                            "source_likes": pm.get("like_count", 0),
                            "source_shares": pm.get("retweet_count", 0),
                            "source_comments": pm.get("reply_count", 0),
                            "source_platform": "twitter",
                            "source_url": f"https://twitter.com/i/web/status/{tweet['id']}",
                            "source_page": tweet.get("author_id"),
                            "tags": [],
                            "description": "",
                        })

            except Exception as exc:
                log.warning("Twitter query failed '%s': %s", query, exc)
                continue

    log.info("Twitter scrape: %d image tweets", len(entries))
    return entries
