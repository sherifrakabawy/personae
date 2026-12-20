# SPDX-License-Identifier: AGPL-3.0-or-later
"""
RSS feed source — fetches topics from public news RSS feeds.

Uses feedparser (pure Python, no credentials needed).
Falls back gracefully if a feed is unreachable.
"""
from __future__ import annotations

import json
import logging
import pathlib
import re
from datetime import datetime, timezone
from typing import Optional

from ..schema import Topic

logger = logging.getLogger(__name__)

_FEEDS_FILE = pathlib.Path(__file__).parents[1] / "feeds.json"

# HTML tag stripper
_HTML_RE = re.compile(r"<[^>]+>")
# Regex for extracting items from broken RSS XML
_ITEM_RE = re.compile(
    r"<item>.*?<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>"
    r"(?:.*?<description>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</description>)?.*?</item>",
    re.DOTALL,
)


def _strip_html(text: str) -> str:
    return _HTML_RE.sub("", text or "").strip()


async def _fetch_raw_fallback(url: str, timeout: float = 10.0) -> list[tuple[str, str]]:
    """
    Fallback: fetch raw RSS XML and extract items via regex.
    Used when feedparser fails on malformed XML (common with Egyptian news sites).
    Returns list of (title, summary) tuples.
    """
    try:
        import httpx
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
            resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                # Try homepage scraping as last resort
                return await _scrape_homepage_fallback(url, client)
            text = resp.text
            if "<item" not in text and "<entry" not in text:
                return await _scrape_homepage_fallback(url, client)
            items = []
            for m in _ITEM_RE.finditer(text):
                title = _strip_html(m.group(1)).strip()
                summary = _strip_html(m.group(2) or "").strip()[:500]
                if title and len(title) > 3:
                    items.append((title, summary))
            return items if items else await _scrape_homepage_fallback(url, client)
    except Exception:
        return []


# Regex for extracting headlines from HTML pages
_HEADLINE_RE = re.compile(
    r'<(?:h[1-4]|a)\s[^>]*>([^<]{15,150})</(?:h[1-4]|a)>'
)


async def _scrape_homepage_fallback(rss_url: str, client) -> list[tuple[str, str]]:
    """
    Last resort: scrape the news site's homepage for Arabic headlines.
    Derives homepage URL from RSS URL.
    """
    try:
        from urllib.parse import urlparse
        parsed = urlparse(rss_url)
        homepage = f"{parsed.scheme}://{parsed.netloc}"

        resp = await client.get(homepage, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if resp.status_code != 200:
            return []

        items = []
        seen = set()
        for m in _HEADLINE_RE.finditer(resp.text):
            title = _strip_html(m.group(1)).strip()
            # Only Arabic headlines (skip nav, English, short text)
            if (title and len(title) >= 15
                    and any(c > '\u0600' for c in title)
                    and title not in seen
                    and not any(skip in title for skip in [
                        "الأكثر قراءة", "مواعيد", "اتصل بنا", "من نحن",
                        "سياسة الخصوصية", "الرئيسية", "أخبار عاجلة",
                    ])):
                seen.add(title)
                items.append((title, ""))

        return items[:20]
    except Exception:
        return []


def load_feed_config(country: str) -> list[dict]:
    """Load RSS feed URLs for a country from feeds.json."""
    with open(_FEEDS_FILE, encoding="utf-8") as f:
        all_feeds = json.load(f)
    feeds = all_feeds.get(country, [])
    if not feeds:
        feeds = all_feeds.get("default", [])
    return feeds


async def fetch_rss_topics(
    country: str,
    max_per_feed: int = 10,
    timeout: float = 20.0,
    extra_feeds: Optional[list[dict]] = None,
) -> list[Topic]:
    """
    Fetch topics from RSS feeds for a country.

    Args:
        country:       ISO country code — determines which feeds to use.
        max_per_feed:  Max topics to extract from each feed.
        timeout:       HTTP timeout in seconds per feed.
        extra_feeds:   Additional feed configs to include alongside the defaults.
                       Each dict: {"url": "...", "name": "...", "language": "ar", "tags": [...]}

    Returns:
        List of Topic objects, deduplicated by title.
    """
    try:
        import feedparser
    except ImportError:
        raise ImportError(
            "feedparser is required for RSS collection. "
            "Install with: pip install feedparser"
        )

    feeds = load_feed_config(country)
    if extra_feeds:
        feeds = feeds + extra_feeds

    topics: list[Topic] = []
    seen_titles: set[str] = set()

    for feed_cfg in feeds:
        url      = feed_cfg["url"]
        name     = feed_cfg.get("name", url)
        language = feed_cfg.get("language", "ar")
        tags     = feed_cfg.get("tags", [])

        try:
            # feedparser is synchronous — run in thread with timeout
            import asyncio
            loop = asyncio.get_event_loop()
            try:
                parsed = await asyncio.wait_for(
                    loop.run_in_executor(
                        None, lambda u=url: feedparser.parse(u, request_headers={"User-Agent": "Mozilla/5.0"})
                    ),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Feed timed out after %.0fs: %s", timeout, name)
                continue

            # Try feedparser entries first
            entries = parsed.entries if not parsed.bozo else []
            if parsed.bozo and parsed.entries:
                entries = parsed.entries  # has entries despite parse error

            # Fallback: raw regex extraction for broken XML
            if not entries:
                logger.debug("feedparser failed for %s, trying raw fallback", name)
                raw_items = await _fetch_raw_fallback(url, timeout=timeout)
                count = 0
                for title, summary in raw_items[:max_per_feed]:
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)
                    topics.append(Topic(
                        title           = title,
                        summary         = summary,
                        source          = f"rss:{name}",
                        country         = country,
                        language        = language,
                        relevance_score = 1.0,
                        tags            = tags,
                        fetched_at      = datetime.now(timezone.utc).isoformat(),
                    ))
                    count += 1
                if count:
                    logger.info("Fetched %d topics from %s (raw fallback)", count, name)
                else:
                    logger.warning("Feed %s: feedparser + raw fallback both failed", name)
                continue

            count = 0
            for entry in entries[:max_per_feed]:
                title = _strip_html(entry.get("title", "")).strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)

                summary = _strip_html(
                    entry.get("summary", "") or entry.get("description", "")
                )[:500]

                topics.append(Topic(
                    title           = title,
                    summary         = summary,
                    source          = f"rss:{name}",
                    country         = country,
                    language        = language,
                    relevance_score = 1.0,
                    tags            = tags,
                    fetched_at      = datetime.now(timezone.utc).isoformat(),
                ))
                count += 1

            logger.info("Fetched %d topics from %s", count, name)

        except Exception as e:
            logger.warning("Failed to fetch feed %s: %s", name, e)

    logger.info("Total RSS topics fetched: %d", len(topics))
    return topics
