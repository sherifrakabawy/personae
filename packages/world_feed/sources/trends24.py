# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Trends24 Egypt scraper — real-time Twitter/X trending topics for Egypt.

Scrapes https://trends24.in/egypt/ (free, no API key, no login).
Returns currently trending hashtags and topics.

Called by the daily world feed to inject into hot topics.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_URL = "https://trends24.in/egypt/"
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


async def fetch_egypt_trends() -> list[dict]:
    """
    Fetch currently trending topics in Egypt from trends24.

    Returns list of {topic, is_hashtag} dicts, deduplicated.
    """
    import httpx

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(_URL, headers={"User-Agent": _UA})
            if resp.status_code != 200:
                logger.warning("trends24 returned %d", resp.status_code)
                return []

            # Extract trend links
            raw = re.findall(r'trend[^>]*>([#\u0600-\u06FFa-zA-Z_\d]{2,80})<', resp.text)

            # Deduplicate preserving order
            seen: set[str] = set()
            trends: list[dict] = []
            for t in raw:
                t = t.strip()
                if t and t not in seen:
                    seen.add(t)
                    trends.append({
                        "topic": t,
                        "is_hashtag": t.startswith("#"),
                    })

            logger.info("trends24 Egypt: %d unique trends", len(trends))
            return trends

    except Exception as exc:
        logger.warning("trends24 scrape failed: %s", exc)
        return []
