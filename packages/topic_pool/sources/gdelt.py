# SPDX-License-Identifier: AGPL-3.0-or-later
"""
GDELT source — fetches trending news topics from the GDELT Project.

GDELT is free, no API key required.  It monitors global news in real time.

API used: GDELT DOC 2.0
  https://api.gdeltproject.org/api/v2/doc/doc
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from ..schema import Topic

logger = logging.getLogger(__name__)

_GDELT_API = "https://api.gdeltproject.org/api/v2/doc/doc"

# Country → GDELT sourcecountry code and search terms
_COUNTRY_CONFIG: dict[str, dict] = {
    "eg": {
        "sourcecountry": "EG",
        "sourcelang":    "Arabic",
        "query_terms":   ["مصر", "القاهرة", "الحكومة المصرية"],
    },
    "sa": {
        "sourcecountry": "SA",
        "sourcelang":    "Arabic",
        "query_terms":   ["السعودية", "الرياض", "Vision 2030"],
    },
    "ma": {
        "sourcecountry": "MO",
        "sourcelang":    "Arabic",
        "query_terms":   ["المغرب", "الرباط"],
    },
    "ae": {
        "sourcecountry": "AE",
        "sourcelang":    "Arabic",
        "query_terms":   ["الإمارات", "دبي", "أبوظبي"],
    },
    "default": {
        "sourcecountry": None,
        "sourcelang":    "Arabic",
        "query_terms":   ["العالم العربي"],
    },
}


async def fetch_gdelt_topics(
    country: str,
    max_topics: int = 20,
    timespan: str = "24h",
) -> list[Topic]:
    """
    Fetch trending topics from GDELT for a country.

    Args:
        country:    ISO country code.
        max_topics: Maximum topics to return.
        timespan:   How far back to look ("24h", "48h", "7d").

    Returns:
        List of Topic objects.
    """
    try:
        import httpx
    except ImportError:
        raise ImportError("httpx is required for GDELT. Install with: pip install httpx")

    cfg = _COUNTRY_CONFIG.get(country, _COUNTRY_CONFIG["default"])
    topics: list[Topic] = []
    seen: set[str] = set()

    async with httpx.AsyncClient(timeout=15.0) as client:
        for query_term in cfg["query_terms"]:
            params = {
                "query":    query_term,
                "mode":     "artlist",
                "maxrecords": min(max_topics, 250),
                "timespan": timespan,
                "format":   "json",
            }
            if cfg.get("sourcecountry"):
                params["sourcecountry"] = cfg["sourcecountry"]
            if cfg.get("sourcelang"):
                params["sourcelang"] = cfg["sourcelang"]

            try:
                resp = await client.get(_GDELT_API, params=params)
                resp.raise_for_status()
                data = resp.json()

                for article in (data.get("articles") or []):
                    title = (article.get("title") or "").strip()
                    if not title or title in seen:
                        continue
                    seen.add(title)

                    topics.append(Topic(
                        title           = title,
                        summary         = "",
                        source          = "gdelt",
                        country         = country,
                        language        = "ar",
                        relevance_score = _score_from_seencount(article.get("seencount", 1)),
                        tags            = _infer_tags(title),
                        fetched_at      = datetime.now(timezone.utc).isoformat(),
                    ))

                    if len(topics) >= max_topics:
                        break

            except Exception as e:
                logger.warning("GDELT fetch failed for query '%s': %s", query_term, e)

    logger.info("Fetched %d GDELT topics for %s", len(topics), country)
    return topics


def _score_from_seencount(seencount: int) -> float:
    """Normalise article seencount to 0-1 relevance score."""
    # seencount is number of sources reporting the story
    if seencount >= 50:
        return 1.0
    if seencount >= 20:
        return 0.8
    if seencount >= 5:
        return 0.6
    return 0.4


def _infer_tags(title: str) -> list[str]:
    """Infer topic tags from title keywords."""
    tags = []
    keywords = {
        "economy":  ["اقتصاد", "أسعار", "تضخم", "جنيه", "دولار", "بنك", "تمويل", "استثمار"],
        "politics": ["حكومة", "وزير", "رئيس", "برلمان", "انتخاب", "قانون", "سياسة"],
        "sports":   ["كرة", "مباراة", "فريق", "بطولة", "لاعب", "دوري"],
        "health":   ["صحة", "مستشفى", "دواء", "وباء", "طبيب"],
        "tech":     ["تكنولوجيا", "ذكاء اصطناعي", "إنترنت", "تطبيق"],
        "social":   ["مجتمع", "شباب", "أسرة", "تعليم", "جامعة"],
    }
    for tag, words in keywords.items():
        if any(w in title for w in words):
            tags.append(tag)
    return tags or ["general"]
