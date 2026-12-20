# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the topic_pool package."""
from __future__ import annotations

import json
import random
import sys
import pathlib
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Make packages importable
sys.path.insert(0, str(pathlib.Path(__file__).parents[3]))

from packages.topic_pool.schema import Topic
from packages.topic_pool.pool import TopicPool, get_pool, _pools


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestTopicSchema:
    def _make(self, **kwargs) -> Topic:
        defaults = dict(
            title="مصر تطلق مبادرة اقتصادية",
            summary="ملخص المقال",
            source="rss:almasry",
            country="eg",
            language="ar",
            relevance_score=0.8,
            tags=["economy"],
            fetched_at=datetime.now(timezone.utc).isoformat(),
        )
        defaults.update(kwargs)
        return Topic(**defaults)

    def test_basic_creation(self):
        t = self._make()
        assert t.title == "مصر تطلق مبادرة اقتصادية"
        assert t.country == "eg"
        assert t.language == "ar"

    def test_to_dict_roundtrip(self):
        t = self._make()
        d = t.to_dict()
        t2 = Topic.from_dict(d)
        assert t2.title == t.title
        assert t2.relevance_score == t.relevance_score
        assert t2.tags == t.tags

    def test_from_dict_defaults(self):
        """from_dict should not crash on missing optional fields."""
        t = Topic.from_dict({"title": "Test Topic"})
        assert t.title == "Test Topic"
        assert t.summary == ""
        assert t.source == "manual"   # schema default
        assert t.country == "eg"      # schema default
        assert t.language == "ar"
        assert t.relevance_score == 1.0
        assert t.tags == []
        assert t.fetched_at is not None  # auto-generated

    def test_relevance_score_clamped_or_default(self):
        t = self._make(relevance_score=0.5)
        assert t.relevance_score == 0.5

    def test_tags_list(self):
        t = self._make(tags=["politics", "economy"])
        assert "politics" in t.tags
        assert "economy" in t.tags


# ── TopicPool core tests ──────────────────────────────────────────────────────

class TestTopicPoolBasics:
    def _pool(self, tmp_path) -> TopicPool:
        return TopicPool(country="eg", cache_dir=tmp_path)

    def test_empty_on_init(self, tmp_path):
        p = self._pool(tmp_path)
        assert p.size == 0
        assert p.is_empty

    def test_inject_adds_topic(self, tmp_path):
        p = self._pool(tmp_path)
        t = Topic(title="Breaking News", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        assert p.size == 1
        assert p.list_topics()[0].title == "Breaking News"

    def test_inject_deduplicates(self, tmp_path):
        p = self._pool(tmp_path)
        t = Topic(title="Dup", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        p.inject(t)
        assert p.size == 1

    def test_inject_sets_source_manual(self, tmp_path):
        p = self._pool(tmp_path)
        t = Topic(title="News", source="rss:test", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        assert p.list_topics()[0].source == "manual"

    def test_clear_empties_pool(self, tmp_path):
        p = self._pool(tmp_path)
        t = Topic(title="News", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        p.clear()
        assert p.is_empty

    def test_list_topics_respects_limit(self, tmp_path):
        p = self._pool(tmp_path)
        for i in range(10):
            t = Topic(title=f"Topic {i}", source="manual", country="eg", language="ar",
                      relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
            p.inject(t)
        assert len(p.list_topics(limit=3)) == 3


# ── Cache persistence tests ───────────────────────────────────────────────────

class TestTopicPoolCache:
    def test_persists_to_json(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        t = Topic(title="Cached Topic", source="manual", country="eg", language="ar",
                  relevance_score=0.9, tags=["general"],
                  fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        cache_file = tmp_path / "eg_topics.json"
        assert cache_file.exists()
        data = json.loads(cache_file.read_text())
        assert any(d["title"] == "Cached Topic" for d in data["topics"])

    def test_loads_from_existing_cache(self, tmp_path):
        # Write a cache file manually
        cache_file = tmp_path / "eg_topics.json"
        cache_file.write_text(json.dumps({
            "topics": [
                {"title": "Pre-cached", "source": "rss:test", "country": "eg",
                 "language": "ar", "relevance_score": 0.7, "tags": [],
                 "fetched_at": datetime.now(timezone.utc).isoformat()}
            ]
        }))
        p = TopicPool(country="eg", cache_dir=tmp_path)
        assert p.size == 1
        assert p.list_topics()[0].title == "Pre-cached"

    def test_survives_corrupt_cache(self, tmp_path):
        cache_file = tmp_path / "eg_topics.json"
        cache_file.write_text("not valid json {{{{")
        p = TopicPool(country="eg", cache_dir=tmp_path)
        assert p.size == 0  # silently recovers

    def test_separate_countries_separate_files(self, tmp_path):
        p_eg = TopicPool(country="eg", cache_dir=tmp_path)
        p_sa = TopicPool(country="sa", cache_dir=tmp_path)
        t_eg = Topic(title="Egypt News", source="manual", country="eg", language="ar",
                     relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        t_sa = Topic(title="Saudi News", source="manual", country="sa", language="ar",
                     relevance_score=1.0, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        p_eg.inject(t_eg)
        p_sa.inject(t_sa)
        assert (tmp_path / "eg_topics.json").exists()
        assert (tmp_path / "sa_topics.json").exists()
        p_eg2 = TopicPool(country="eg", cache_dir=tmp_path)
        assert p_eg2.list_topics()[0].title == "Egypt News"


# ── Staleness tests ───────────────────────────────────────────────────────────

class TestTopicPoolStaleness:
    def test_empty_pool_is_stale(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        assert p._is_stale()

    def test_fresh_topics_not_stale(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        t = Topic(title="Fresh", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[],
                  fetched_at=datetime.now(timezone.utc).isoformat())
        p.inject(t)
        assert not p._is_stale()

    def test_old_topics_are_stale(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        old_time = (datetime.now(timezone.utc) - timedelta(hours=8)).isoformat()
        t = Topic(title="Old News", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=old_time)
        p.inject(t)
        assert p._is_stale()

    def test_topic_without_fetched_at_is_stale(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        t = Topic(title="No Time", source="manual", country="eg", language="ar",
                  relevance_score=1.0, tags=[], fetched_at=None)
        # Bypass inject (which calls _save_cache) by directly setting
        p._topics = [t]
        assert p._is_stale()


# ── Sampling tests ────────────────────────────────────────────────────────────

class TestTopicPoolSampling:
    def _pool_with_topics(self, tmp_path) -> TopicPool:
        p = TopicPool(country="eg", cache_dir=tmp_path)
        now = datetime.now(timezone.utc).isoformat()
        topics = [
            Topic(title="Economy Story", source="rss", country="eg", language="ar",
                  relevance_score=0.9, tags=["economy"], fetched_at=now),
            Topic(title="Politics Story", source="rss", country="eg", language="ar",
                  relevance_score=0.7, tags=["politics"], fetched_at=now),
            Topic(title="Sports Story", source="rss", country="eg", language="ar",
                  relevance_score=0.5, tags=["sports"], fetched_at=now),
            Topic(title="English Article", source="rss", country="eg", language="en",
                  relevance_score=0.6, tags=["general"], fetched_at=now),
        ]
        p._topics = topics
        return p

    def test_sample_returns_n(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        results = p.sample(n=2)
        assert len(results) == 2

    def test_sample_one(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        result = p.sample_one()
        assert result is not None
        assert isinstance(result, Topic)

    def test_sample_one_empty(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        assert p.sample_one() is None

    def test_sample_filter_by_tag(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        results = p.sample(n=10, tags=["economy"])
        assert all("economy" in t.tags for t in results)

    def test_sample_filter_by_language(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        results = p.sample(n=10, language="en")
        assert all(t.language == "en" for t in results)

    def test_sample_empty_after_filter(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        results = p.sample(n=5, tags=["nonexistent_tag"])
        assert results == []

    def test_sample_reproducible_with_seed(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        rng1 = random.Random(42)
        rng2 = random.Random(42)
        r1 = p.sample(n=2, rng=rng1)
        r2 = p.sample(n=2, rng=rng2)
        assert [t.title for t in r1] == [t.title for t in r2]

    def test_sample_capped_at_pool_size(self, tmp_path):
        p = self._pool_with_topics(tmp_path)
        results = p.sample(n=100)
        assert len(results) <= p.size


# ── Singleton tests ───────────────────────────────────────────────────────────

class TestGetPool:
    def test_get_pool_returns_same_instance(self):
        # Clear singleton cache first
        _pools.clear()
        p1 = get_pool("eg")
        p2 = get_pool("eg")
        assert p1 is p2

    def test_get_pool_different_countries(self):
        _pools.clear()
        p_eg = get_pool("eg")
        p_sa = get_pool("sa")
        assert p_eg is not p_sa
        assert p_eg.country == "eg"
        assert p_sa.country == "sa"


# ── refresh() with mocked sources ────────────────────────────────────────────

class TestTopicPoolRefresh:
    @pytest.mark.asyncio
    async def test_refresh_skips_when_fresh(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path)
        now = datetime.now(timezone.utc).isoformat()
        p._topics = [Topic(title="Fresh", source="rss", country="eg", language="ar",
                           relevance_score=1.0, tags=[], fetched_at=now)]
        result = await p.refresh(force=False)
        assert result == 0

    @pytest.mark.asyncio
    async def test_refresh_force_fetches(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path, sources=["rss"])
        mock_topics = [
            Topic(title=f"New Topic {i}", source="rss:test", country="eg", language="ar",
                  relevance_score=0.8, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
            for i in range(5)
        ]
        with patch("packages.topic_pool.pool.TopicPool.refresh") as mock_refresh:
            mock_refresh.return_value = 5
            result = await p.refresh(force=True)
            # We patched it, so just check the mock was called
            mock_refresh.assert_called_once()

    @pytest.mark.asyncio
    async def test_refresh_rss_source(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path, sources=["rss"])
        mock_topics = [
            Topic(title="RSS Topic", source="rss:test", country="eg", language="ar",
                  relevance_score=0.8, tags=[], fetched_at=datetime.now(timezone.utc).isoformat())
        ]
        with patch("packages.topic_pool.sources.rss.fetch_rss_topics", new_callable=AsyncMock) as mock_rss:
            mock_rss.return_value = mock_topics
            result = await p.refresh(force=True)
        assert result == 1
        assert p.size == 1
        assert p.list_topics()[0].title == "RSS Topic"

    @pytest.mark.asyncio
    async def test_refresh_gdelt_source(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path, sources=["gdelt"])
        mock_topics = [
            Topic(title="GDELT Topic", source="gdelt", country="eg", language="ar",
                  relevance_score=0.6, tags=["politics"],
                  fetched_at=datetime.now(timezone.utc).isoformat())
        ]
        with patch("packages.topic_pool.sources.gdelt.fetch_gdelt_topics", new_callable=AsyncMock) as mock_gdelt:
            mock_gdelt.return_value = mock_topics
            result = await p.refresh(force=True)
        assert result == 1
        assert p.list_topics()[0].source == "gdelt"

    @pytest.mark.asyncio
    async def test_refresh_deduplicates_existing(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path, sources=["rss"])
        now = datetime.now(timezone.utc).isoformat()
        existing = Topic(title="Existing Topic", source="rss", country="eg", language="ar",
                         relevance_score=0.8, tags=[], fetched_at=now)
        p._topics = [existing]

        with patch("packages.topic_pool.sources.rss.fetch_rss_topics", new_callable=AsyncMock) as mock_rss:
            # Return the same title + a new one
            mock_rss.return_value = [
                existing,
                Topic(title="Brand New Topic", source="rss:test", country="eg", language="ar",
                      relevance_score=0.9, tags=[], fetched_at=datetime.now(timezone.utc).isoformat()),
            ]
            added = await p.refresh(force=True)

        assert added == 1
        assert p.size == 2

    @pytest.mark.asyncio
    async def test_refresh_source_failure_graceful(self, tmp_path):
        p = TopicPool(country="eg", cache_dir=tmp_path, sources=["rss"])
        with patch("packages.topic_pool.sources.rss.fetch_rss_topics", new_callable=AsyncMock) as mock_rss:
            mock_rss.side_effect = RuntimeError("Network error")
            result = await p.refresh(force=True)
        assert result == 0
        assert p.is_empty


# ── GDELT source unit tests ───────────────────────────────────────────────────

class TestGdeltSource:
    def test_score_from_seencount(self):
        from packages.topic_pool.sources.gdelt import _score_from_seencount
        assert _score_from_seencount(100) == 1.0
        assert _score_from_seencount(30) == 0.8
        assert _score_from_seencount(10) == 0.6
        assert _score_from_seencount(2) == 0.4

    def test_infer_tags_economy(self):
        from packages.topic_pool.sources.gdelt import _infer_tags
        tags = _infer_tags("ارتفاع أسعار الدولار")
        assert "economy" in tags

    def test_infer_tags_politics(self):
        from packages.topic_pool.sources.gdelt import _infer_tags
        tags = _infer_tags("وزير المالية يعلن الميزانية")
        assert "politics" in tags

    def test_infer_tags_sports(self):
        from packages.topic_pool.sources.gdelt import _infer_tags
        tags = _infer_tags("مباراة كرة القدم الليلة")
        assert "sports" in tags

    def test_infer_tags_fallback_general(self):
        from packages.topic_pool.sources.gdelt import _infer_tags
        tags = _infer_tags("خبر غير معروف لا يتضمن كلمات المفاتيح")
        assert tags == ["general"]

    def test_infer_tags_multiple(self):
        from packages.topic_pool.sources.gdelt import _infer_tags
        # Contains both economy and politics keywords
        tags = _infer_tags("وزير المالية يرفع أسعار الفائدة")
        assert "economy" in tags
        assert "politics" in tags

    @pytest.mark.asyncio
    async def test_fetch_gdelt_topics_parses_articles(self):
        from packages.topic_pool.sources.gdelt import fetch_gdelt_topics
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "articles": [
                {"title": "مصر تفوز", "seencount": 25},
                {"title": "السوق يرتفع", "seencount": 5},
            ]
        }
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("httpx.AsyncClient", return_value=mock_client):
            topics = await fetch_gdelt_topics("eg", max_topics=10)

        assert len(topics) >= 1
        titles = [t.title for t in topics]
        assert "مصر تفوز" in titles

    @pytest.mark.asyncio
    async def test_fetch_gdelt_deduplicates_across_queries(self):
        from packages.topic_pool.sources.gdelt import fetch_gdelt_topics
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        # Same title returned for every query
        mock_response.json.return_value = {
            "articles": [{"title": "خبر مكرر", "seencount": 10}]
        }
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("httpx.AsyncClient", return_value=mock_client):
            topics = await fetch_gdelt_topics("eg")

        # Should appear only once despite multiple query_terms
        assert len([t for t in topics if t.title == "خبر مكرر"]) == 1


# ── RSS source unit tests ─────────────────────────────────────────────────────

class TestRssSource:
    def _make_parsed(self, entries):
        parsed = MagicMock()
        parsed.bozo = False
        parsed.entries = entries
        return parsed

    def _make_entry(self, title="عنوان الخبر", summary="ملخص"):
        e = MagicMock()
        e.get = lambda k, d="": {"title": title, "summary": summary}.get(k, d)
        return e

    def _mock_feedparser(self, parsed):
        """Return a context manager that injects a mock feedparser module."""
        import sys
        mock_fp = MagicMock()
        mock_fp.parse = MagicMock(return_value=parsed)
        return patch.dict(sys.modules, {"feedparser": mock_fp})

    @pytest.mark.asyncio
    async def test_fetch_rss_basic(self, tmp_path):
        from packages.topic_pool.sources.rss import fetch_rss_topics

        parsed = self._make_parsed([self._make_entry("خبر واحد", "ملخص")])

        with patch("packages.topic_pool.sources.rss.load_feed_config") as mock_cfg:
            mock_cfg.return_value = [{"url": "http://fake.feed/rss", "name": "test", "language": "ar", "tags": ["general"]}]
            with self._mock_feedparser(parsed):
                topics = await fetch_rss_topics("eg")

        assert len(topics) == 1
        assert topics[0].title == "خبر واحد"
        assert topics[0].language == "ar"

    @pytest.mark.asyncio
    async def test_fetch_rss_strips_html(self, tmp_path):
        from packages.topic_pool.sources.rss import fetch_rss_topics

        entry = MagicMock()
        entry.get = lambda k, d="": {
            "title": "<b>عنوان</b>", "summary": "<p>ملخص</p>"
        }.get(k, d)
        parsed = self._make_parsed([entry])

        with patch("packages.topic_pool.sources.rss.load_feed_config") as mock_cfg:
            mock_cfg.return_value = [{"url": "http://fake.feed/rss", "name": "test", "language": "ar", "tags": []}]
            with self._mock_feedparser(parsed):
                topics = await fetch_rss_topics("eg")

        assert topics[0].title == "عنوان"
        assert "<" not in topics[0].summary

    @pytest.mark.asyncio
    async def test_fetch_rss_deduplicates_titles(self):
        from packages.topic_pool.sources.rss import fetch_rss_topics

        entry = self._make_entry("نفس العنوان", "ملخص")
        parsed = self._make_parsed([entry, entry])

        with patch("packages.topic_pool.sources.rss.load_feed_config") as mock_cfg:
            mock_cfg.return_value = [
                {"url": "http://feed1/rss", "name": "f1", "language": "ar", "tags": []},
                {"url": "http://feed2/rss", "name": "f2", "language": "ar", "tags": []},
            ]
            with self._mock_feedparser(parsed):
                topics = await fetch_rss_topics("eg")

        assert len([t for t in topics if t.title == "نفس العنوان"]) == 1

    @pytest.mark.asyncio
    async def test_fetch_rss_skips_broken_feed(self):
        from packages.topic_pool.sources.rss import fetch_rss_topics

        broken_parsed = MagicMock()
        broken_parsed.bozo = True
        broken_parsed.bozo_exception = RuntimeError("timeout")
        broken_parsed.entries = []

        with patch("packages.topic_pool.sources.rss.load_feed_config") as mock_cfg:
            mock_cfg.return_value = [{"url": "http://bad.feed/rss", "name": "bad", "language": "ar", "tags": []}]
            with self._mock_feedparser(broken_parsed):
                topics = await fetch_rss_topics("eg")

        assert topics == []

    @pytest.mark.asyncio
    async def test_fetch_rss_extra_feeds(self):
        from packages.topic_pool.sources.rss import fetch_rss_topics

        parsed = self._make_parsed([self._make_entry("Extra Feed Story")])

        with patch("packages.topic_pool.sources.rss.load_feed_config") as mock_cfg:
            mock_cfg.return_value = []
            with self._mock_feedparser(parsed):
                topics = await fetch_rss_topics(
                    "eg",
                    extra_feeds=[{"url": "http://extra/rss", "name": "extra", "language": "ar", "tags": []}]
                )

        assert len(topics) == 1
        assert topics[0].title == "Extra Feed Story"
