# SPDX-License-Identifier: AGPL-3.0-or-later
"""
TopicPool — manages a cache of trending topics for a country.

Backed by a JSON file so topics persist across restarts and are accessible
without a live network connection.  The pool auto-refreshes when topics are
stale (default: 6 hours).

Usage:
    pool = TopicPool(country="eg")
    await pool.refresh()              # fetch fresh topics from all sources
    topic = pool.sample()             # weighted random pick
    pool.inject(Topic(title="..."))   # add a manual topic
"""
from __future__ import annotations

import json
import logging
import pathlib
import random
from datetime import datetime, timedelta, timezone
from typing import Optional

from .schema import Topic

logger = logging.getLogger(__name__)

# Default cache directory: output/topic_cache/
_DEFAULT_CACHE_DIR = pathlib.Path(__file__).parents[3] / "output" / "topic_cache"

_STALE_HOURS = 6       # Refresh if cache is older than this
_MAX_POOL_SIZE = 200   # Keep only the N most recent/relevant topics


class TopicPool:
    """
    Country-scoped topic pool.

    Thread-safe for reads; refresh() and inject() should not be called
    concurrently (the scheduler calls them sequentially).
    """

    def __init__(
        self,
        country: str = "eg",
        cache_dir: Optional[pathlib.Path] = None,
        sources: Optional[list[str]] = None,
    ):
        """
        Args:
            country:   ISO country code.
            cache_dir: Directory for JSON cache files.
            sources:   Which sources to use on refresh: "rss", "gdelt", or both.
                       Default: ["rss", "gdelt"]
        """
        self.country   = country
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
        self.sources   = sources or ["rss", "gdelt"]
        self._topics: list[Topic] = []
        self._cache_path = self.cache_dir / f"{country}_topics.json"
        self._load_cache()

    # ── Public API ────────────────────────────────────────────────────────────

    async def refresh(self, force: bool = False) -> int:
        """
        Fetch fresh topics from all configured sources.

        Skips refresh if the cache is recent enough, unless force=True.

        Returns:
            Number of new topics added.
        """
        if not force and not self._is_stale():
            logger.info("Topic pool for %s is fresh — skipping refresh.", self.country)
            return 0

        new_topics: list[Topic] = []

        if "rss" in self.sources:
            try:
                from .sources.rss import fetch_rss_topics
                rss_topics = await fetch_rss_topics(self.country)
                new_topics.extend(rss_topics)
                logger.info("RSS: %d topics", len(rss_topics))
            except Exception as e:
                logger.warning("RSS fetch failed: %s", e)

        if "gdelt" in self.sources:
            try:
                from .sources.gdelt import fetch_gdelt_topics
                gdelt_topics = await fetch_gdelt_topics(self.country)
                new_topics.extend(gdelt_topics)
                logger.info("GDELT: %d topics", len(gdelt_topics))
            except Exception as e:
                logger.warning("GDELT fetch failed: %s", e)

        if new_topics:
            # Merge with existing, deduplicate by title, keep most recent
            existing_titles = {t.title for t in self._topics}
            added = [t for t in new_topics if t.title not in existing_titles]
            self._topics = (added + self._topics)[:_MAX_POOL_SIZE]
            self._save_cache()
            logger.info("Topic pool refreshed: +%d new, %d total", len(added), len(self._topics))
            return len(added)

        logger.warning("No topics fetched from any source.")
        return 0

    def sample(
        self,
        n: int = 1,
        tags: Optional[list[str]] = None,
        language: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> list[Topic]:
        """
        Weighted-random sample of topics.

        Args:
            n:        Number of topics to return.
            tags:     If set, only sample from topics with at least one matching tag.
            language: If set, only sample from topics in this language.
            rng:      Optional seeded random instance for reproducibility.

        Returns:
            List of Topic objects (may be shorter than n if pool is small).
        """
        pool = self._topics

        if tags:
            tag_set = set(tags)
            pool = [t for t in pool if tag_set.intersection(t.tags)]

        if language:
            pool = [t for t in pool if t.language == language]

        if not pool:
            return []

        rng = rng or random.Random()
        weights = [t.relevance_score for t in pool]
        k = min(n, len(pool))

        try:
            return rng.choices(pool, weights=weights, k=k)
        except Exception:
            return pool[:k]

    def sample_one(self, **kwargs) -> Optional[Topic]:
        """Convenience: sample a single topic or None if pool is empty."""
        results = self.sample(n=1, **kwargs)
        return results[0] if results else None

    def inject(self, topic: Topic) -> None:
        """
        Manually inject a topic into the pool.

        Injected topics have source="manual" and are persisted to the cache.
        """
        topic.source = "manual"
        # Avoid duplicates
        if any(t.title == topic.title for t in self._topics):
            return
        self._topics.insert(0, topic)
        if len(self._topics) > _MAX_POOL_SIZE:
            self._topics = self._topics[:_MAX_POOL_SIZE]
        self._save_cache()
        logger.info("Injected manual topic: %s", topic.title[:60])

    def list_topics(self, limit: int = 50) -> list[Topic]:
        """Return the current pool contents (newest first)."""
        return self._topics[:limit]

    def clear(self) -> None:
        """Clear all topics and reset the cache."""
        self._topics = []
        self._save_cache()

    @property
    def size(self) -> int:
        return len(self._topics)

    @property
    def is_empty(self) -> bool:
        return len(self._topics) == 0

    # ── Cache management ──────────────────────────────────────────────────────

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            with open(self._cache_path, encoding="utf-8") as f:
                data = json.load(f)
            self._topics = [Topic.from_dict(d) for d in data.get("topics", [])]
            logger.debug("Loaded %d topics from cache for %s", len(self._topics), self.country)
        except Exception as e:
            logger.warning("Failed to load topic cache for %s: %s", self.country, e)
            self._topics = []

    def _save_cache(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(self._cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"topics": [t.to_dict() for t in self._topics]},
                    f, ensure_ascii=False, indent=2,
                )
        except Exception as e:
            logger.warning("Failed to save topic cache for %s: %s", self.country, e)

    def _is_stale(self) -> bool:
        """True if the cache is older than _STALE_HOURS or empty."""
        if not self._topics:
            return True
        try:
            newest = max(
                datetime.fromisoformat(t.fetched_at)
                for t in self._topics
                if t.fetched_at
            )
            # Make timezone-aware if naive
            if newest.tzinfo is None:
                newest = newest.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - newest
            return age > timedelta(hours=_STALE_HOURS)
        except Exception:
            return True


# ── Module-level singleton cache (one pool per country) ───────────────────────

_pools: dict[str, TopicPool] = {}


def get_pool(country: str = "eg") -> TopicPool:
    """Get or create the singleton TopicPool for a country."""
    if country not in _pools:
        _pools[country] = TopicPool(country=country)
    return _pools[country]
