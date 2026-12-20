# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Apify-based Facebook meme importer.

Uses the Apify Facebook Pages Scraper actor to pull recent image posts from
Egyptian meme pages. Requires APIFY_TOKEN env var.

Usage:
    results = await fetch_facebook_page_memes(
        page_urls=["https://www.facebook.com/fekramisriya", ...],
        posts_per_page=50,
    )

The returned list is in the manual importer schema, ready for `import_from_list()`.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

log = logging.getLogger(__name__)

_APIFY_BASE = "https://api.apify.com/v2"
# Apify's Facebook Pages Scraper actor
_ACTOR_ID = "apify~facebook-pages-scraper"

# Well-known Egyptian meme/culture pages (public)
EGYPT_MEME_PAGES = [
    "https://www.facebook.com/fekramisriya",       # فكرة مصرية — 12M+ followers
    "https://www.facebook.com/egyptmemes",
    "https://www.facebook.com/Elwatannews",
    "https://www.facebook.com/sarcasm.co",         # Arab sarcasm
    "https://www.facebook.com/yomyelegy",
    "https://www.facebook.com/NoonAcademy.eg",
    "https://www.facebook.com/kharabeesh",
    "https://www.facebook.com/masrawy",
    "https://www.facebook.com/youm7",
]


async def fetch_facebook_page_memes(
    page_urls: list[str],
    posts_per_page: int = 100,
    apify_token: Optional[str] = None,
) -> list[dict]:
    """
    Run the Apify Facebook scraper and return meme entries (manual importer schema).

    Only image posts are returned; video and text-only posts are filtered out.
    """
    token = apify_token or os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN environment variable not set")

    # Build actor input
    actor_input = {
        "startUrls": [{"url": u} for u in page_urls],
        "resultsType": "posts",
        "resultsLimit": posts_per_page,
        "scrapeAbout": False,
        "scrapeReviews": False,
        "scrapeServices": False,
        "scrapePhotos": False,
        "proxy": {"useApifyProxy": True},
    }

    async with httpx.AsyncClient(timeout=300) as client:
        # Start run
        resp = await client.post(
            f"{_APIFY_BASE}/acts/{_ACTOR_ID}/runs",
            params={"token": token},
            json={"input": actor_input, "memory": 1024},
        )
        resp.raise_for_status()
        run_id = resp.json()["data"]["id"]
        log.info("Apify run started: %s", run_id)

        # Wait for completion (poll every 10s, max 10 min)
        import asyncio
        for _ in range(60):
            await asyncio.sleep(10)
            status_resp = await client.get(
                f"{_APIFY_BASE}/actor-runs/{run_id}",
                params={"token": token},
            )
            status = status_resp.json()["data"]["status"]
            if status == "SUCCEEDED":
                break
            elif status in ("FAILED", "ABORTED", "TIMED-OUT"):
                raise RuntimeError(f"Apify run {run_id} ended with status: {status}")
        else:
            raise TimeoutError(f"Apify run {run_id} did not complete within 10 minutes")

        # Fetch dataset
        dataset_id = status_resp.json()["data"]["defaultDatasetId"]
        items_resp = await client.get(
            f"{_APIFY_BASE}/datasets/{dataset_id}/items",
            params={"token": token, "format": "json", "limit": posts_per_page * len(page_urls)},
        )
        items_resp.raise_for_status()
        posts = items_resp.json()

    entries = []
    for post in posts:
        # Only keep image posts
        media = post.get("media") or []
        image_url = None
        for m in media:
            if m.get("__typename") == "Photo" and m.get("url"):
                image_url = m["url"]
                break
        if not image_url:
            # Try top-level photo
            if post.get("topImage"):
                image_url = post["topImage"]
        if not image_url:
            continue

        likes = post.get("likes", 0) or 0
        shares = (post.get("shares") or {}).get("count", 0) or 0
        comments = post.get("comments", 0) or 0

        entries.append({
            "image_url": image_url,
            "title": None,
            "description": "",
            "tags": [],
            "source_likes": likes,
            "source_shares": shares,
            "source_comments": comments,
            "source_platform": "facebook",
            "source_url": post.get("url"),
            "source_page": post.get("pageName") or post.get("pageUrl"),
        })

    log.info("Apify Facebook scrape: %d image posts from %d pages", len(entries), len(page_urls))
    return entries
