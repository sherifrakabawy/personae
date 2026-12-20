# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Corpus Index — loads raw corpus files into a date+category searchable index.

No vector DB needed — the corpus is small enough (~700K records) to fit in memory
as a dict keyed by (year, month, category). Keyword search handles topic matching.

Usage:
    idx = CorpusIndex("/path/to/data/raw")
    idx.load()
    results = idx.query(date(2024, 3, 15), topic="مسلسلات رمضان", max_results=10)
"""
from __future__ import annotations

import json
import logging
import pathlib
import re
from collections import defaultdict
from datetime import date
from typing import Optional

logger = logging.getLogger(__name__)


class CorpusRecord:
    """A single record from any source."""
    __slots__ = ("date", "text", "source", "category", "engagement", "is_colloquial")

    def __init__(self, date: str, text: str, source: str = "",
                 category: str = "general", engagement: int = 0,
                 is_colloquial: bool = False):
        self.date = date
        self.text = text
        self.source = source
        self.category = category
        self.engagement = engagement
        self.is_colloquial = is_colloquial


class CorpusIndex:
    """
    In-memory index over the raw corpus.

    Indexed by (year, month) for fast date range lookups.
    Keyword search for topic matching.
    """

    def __init__(self, raw_dir: str | pathlib.Path):
        self.raw_dir = pathlib.Path(raw_dir)
        # (year, month) → list[CorpusRecord]
        self._by_month: dict[tuple[int, int], list[CorpusRecord]] = defaultdict(list)
        self._loaded = False
        self._record_count = 0

    def load(self):
        """Load all raw JSONL files into memory."""
        if self._loaded:
            return

        if not self.raw_dir.exists():
            logger.warning("Raw corpus dir not found: %s", self.raw_dir)
            self._loaded = True
            return

        for source_dir in sorted(self.raw_dir.iterdir()):
            if not source_dir.is_dir():
                continue
            source_name = source_dir.name

            for jsonl_file in sorted(source_dir.rglob("*.jsonl")):
                try:
                    with open(jsonl_file, encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            record = self._parse_record(line, source_name)
                            if record and len(record.text) >= 10:
                                try:
                                    y, m = int(record.date[:4]), int(record.date[5:7])
                                    self._by_month[(y, m)].append(record)
                                    self._record_count += 1
                                except (ValueError, IndexError):
                                    pass
                except Exception as exc:
                    logger.debug("Failed to load %s: %s", jsonl_file, exc)

        self._loaded = True
        logger.info("Corpus index loaded: %d records across %d months",
                     self._record_count, len(self._by_month))

    def _parse_record(self, line: str, source_name: str) -> Optional[CorpusRecord]:
        """Parse a JSONL line into a CorpusRecord."""
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return None

        # Different sources have different schemas
        if source_name == "youtube":
            return CorpusRecord(
                date=d.get("date", ""),
                text=d.get("text", ""),
                source="youtube",
                category=_guess_category(d.get("text", "")),
                engagement=d.get("engagement", 0),
                is_colloquial=d.get("is_colloquial", False),
            )
        elif source_name == "reddit":
            return CorpusRecord(
                date=d.get("date", ""),
                text=d.get("text", ""),
                source="reddit",
                category=_guess_category(d.get("text", "")),
                engagement=d.get("engagement", 0),
                is_colloquial=d.get("is_colloquial", False),
            )
        elif source_name in ("news_sites", "news_rss", "gdelt"):
            return CorpusRecord(
                date=d.get("date", ""),
                text=d.get("headline_raw", "") or d.get("headline_amma", ""),
                source=d.get("source", source_name),
                category=d.get("category", "general"),
                engagement=0,
                is_colloquial=False,
            )
        elif source_name == "wikipedia":
            return CorpusRecord(
                date=d.get("date", ""),
                text=d.get("headline_raw", ""),
                source="wikipedia",
                category=d.get("category", "general"),
                engagement=0,
                is_colloquial=False,
            )
        elif source_name == "google_trends":
            return CorpusRecord(
                date=d.get("date", ""),
                text=d.get("query", ""),
                source="google_trends",
                category="trending",
                engagement=d.get("volume", 0),
                is_colloquial=False,
            )
        else:
            text = d.get("text", "") or d.get("headline_raw", "") or d.get("title", "")
            return CorpusRecord(
                date=d.get("date", ""),
                text=text,
                source=source_name,
            ) if text else None

    def query(
        self,
        target_date: date,
        topic: str = "",
        category: str = "",
        max_results: int = 20,
        prefer_colloquial: bool = True,
        date_window_months: int = 3,
    ) -> list[CorpusRecord]:
        """
        Query the corpus for records relevant to a date + topic.

        Args:
            target_date:         Center date for the query
            topic:               Topic keywords to match (Arabic or English)
            category:            Filter by category (sports, entertainment, etc.)
            max_results:         Max records to return
            prefer_colloquial:   Rank colloquial records higher
            date_window_months:  How many months around target_date to search

        Returns:
            List of CorpusRecord, ranked by relevance.
        """
        if not self._loaded:
            self.load()

        # Collect candidate records from the date window
        candidates: list[CorpusRecord] = []
        y, m = target_date.year, target_date.month

        for offset in range(date_window_months):
            adj_m = m - offset
            adj_y = y
            if adj_m <= 0:
                adj_m += 12
                adj_y -= 1
            records = self._by_month.get((adj_y, adj_m), [])
            candidates.extend(records)

            # Also check forward month
            if offset > 0:
                fwd_m = m + offset
                fwd_y = y
                if fwd_m > 12:
                    fwd_m -= 12
                    fwd_y += 1
                candidates.extend(self._by_month.get((fwd_y, fwd_m), []))

        # Filter by category if specified
        if category:
            candidates = [r for r in candidates if r.category == category]

        # Score by topic relevance
        if topic:
            topic_words = set(_tokenize(topic))
            scored = []
            for r in candidates:
                record_words = set(_tokenize(r.text))
                overlap = len(topic_words & record_words)
                if overlap == 0:
                    continue
                score = overlap * 10
                if r.is_colloquial and prefer_colloquial:
                    score += 5
                score += min(r.engagement, 100) / 10  # engagement boost, capped
                scored.append((score, r))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [r for _, r in scored[:max_results]]
        else:
            # No topic filter — return highest engagement
            candidates.sort(key=lambda r: (
                r.is_colloquial if prefer_colloquial else False,
                r.engagement,
            ), reverse=True)
            return candidates[:max_results]

    def query_for_persona(
        self,
        target_date: date,
        topic: str = "",
        interests: list[str] | None = None,
        max_results: int = 10,
    ) -> str:
        """
        Query and format results as a context string for persona prompts.

        Returns colloquial-first facts that the persona would know.
        Formatted as a compact block — no MSA headers.
        """
        results = self.query(
            target_date=target_date,
            topic=topic,
            max_results=max_results * 2,  # over-fetch, then filter
            prefer_colloquial=True,
            date_window_months=6,  # wide window — persona remembers last 6 months
        )

        if not results:
            return ""

        # Separate colloquial (use directly) from MSA (use as facts)
        colloquial = [r for r in results if r.is_colloquial]
        facts = [r for r in results if not r.is_colloquial]

        lines = []

        # Colloquial voices first — real Egyptian reactions (filter for Egyptian markers)
        _EGYPTIAN_MARKERS = {"بيقول", "عشان", "دلوقتي", "كده", "بتاع", "يعني",
                            "والله", "بجد", "خلاص", "ربنا", "والنبي", "يا سيدي",
                            "بص", "يا عم", "يا سلام", "بتاعت", "دي", "ده"}
        egyptian = [r for r in colloquial
                    if sum(1 for m in _EGYPTIAN_MARKERS if m in r.text) >= 2]
        if not egyptian:
            egyptian = colloquial  # fallback if filter too strict
        if egyptian:
            lines.append("ناس بتقول:")
            for r in egyptian[:5]:
                text = r.text.strip()
                if len(text) > 150:
                    text = text[:150].rsplit(" ", 1)[0]
                lines.append(f'  "{text}"')

        # Facts as compact bullet points
        if facts:
            if lines:
                lines.append("")
            lines.append("اللي حصل:")
            for r in facts[:5]:
                text = r.text.strip()
                # Truncate to short phrase
                for sep in ["...", "،", " — ", " - "]:
                    if sep in text:
                        text = text[:text.index(sep)]
                        break
                if len(text) > 60:
                    text = text[:60].rsplit(" ", 1)[0]
                lines.append(f"  - {text}")

        return "\n".join(lines)

    @property
    def record_count(self) -> int:
        return self._record_count

    @property
    def month_count(self) -> int:
        return len(self._by_month)


# ── Helpers ──────────────────────────────────────────────────────────────────

_CATEGORY_KEYWORDS = {
    "sports":         ["كرة", "مباراة", "دوري", "أهلي", "زمالك", "منتخب", "هدف", "football", "match"],
    "entertainment":  ["فيلم", "مسلسل", "فنان", "رمضان مسلسل", "سينما", "أغنية", "movie", "series"],
    "political":      ["حكومة", "وزير", "رئيس", "برلمان", "سياسة", "government", "minister"],
    "economic":       ["أسعار", "دولار", "جنيه", "تضخم", "غلاء", "price", "inflation"],
    "religious":      ["أزهر", "كنيسة", "فتوى", "رمضان", "عيد", "mosque"],
}


def _guess_category(text: str) -> str:
    text_lower = text.lower()
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return cat
    return "general"


_ARABIC_WORD = re.compile(r'[\u0600-\u06FF]+')
_LATIN_WORD = re.compile(r'[a-zA-Z]+')


def _tokenize(text: str) -> list[str]:
    """Simple word tokenizer for Arabic + Latin."""
    words = _ARABIC_WORD.findall(text) + _LATIN_WORD.findall(text.lower())
    return [w for w in words if len(w) > 2]
