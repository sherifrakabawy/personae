# SPDX-License-Identifier: AGPL-3.0-or-later
"""
World Corpus schema — DayRecord and sub-event types.

Every record stores both raw (MSA/English) and colloquial (amma) versions.
The amma fields are populated in a separate translation pass via Claude Batch API.
JSONL format: one DayRecord per line, one file per year.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional


@dataclass
class NewsEvent:
    """A news event — politics, security, social, economy."""
    headline_raw: str                   # original language (MSA or English)
    headline_amma: str = ""             # Egyptian colloquial translation
    summary_raw: str = ""
    summary_amma: str = ""
    category: str = "general"           # economic, political, security, religious, social, entertainment
    intensity: float = 0.5              # 0 = local noise, 1 = national crisis
    source: str = ""                    # gdelt, youtube, telegram, reddit, wikipedia
    source_url: str = ""
    language: str = "ar"                # original language


@dataclass
class EntertainmentEvent:
    """Entertainment: series, movies, songs, celebrity drama."""
    type: str = ""                      # series, movie, song, concert, celebrity_drama, meme
    title: str = ""                     # e.g. "تحت الوصاية ٢"
    people: list[str] = field(default_factory=list)  # actors, singers involved
    description_raw: str = ""
    description_amma: str = ""
    source: str = ""
    source_url: str = ""


@dataclass
class SportResult:
    """Football match result."""
    competition: str = ""               # CSL, CAF_CL, AFCON, friendly
    home_team: str = ""
    away_team: str = ""
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    source: str = ""


@dataclass
class CommoditySnapshot:
    """Daily commodity prices."""
    usd_egp: Optional[float] = None
    gold_21k_gram: Optional[float] = None
    chicken_kg: Optional[float] = None
    bread_baladi: Optional[float] = None
    fuel_92_liter: Optional[float] = None
    source: str = ""


@dataclass
class SocialPost:
    """A social media post/comment — YouTube, Reddit, Telegram."""
    text: str = ""
    platform: str = ""                  # youtube, reddit, telegram
    source_id: str = ""                 # video_id, post_id, channel_id
    source_url: str = ""
    author: str = ""                    # anonymized or username
    engagement: int = 0                 # likes, upvotes, reactions
    language: str = "ar"
    is_colloquial: bool = False         # True if already in Egyptian amma


@dataclass
class TrendingQuery:
    """A Google Trends trending search."""
    query: str = ""
    query_amma: str = ""                # colloquial version if different
    volume: int = 0                     # relative search interest
    category: str = ""


@dataclass
class DayRecord:
    """
    Complete world state for a single day.

    One DayRecord per date. Stored as JSONL (one per line).
    All _amma fields are populated in a separate translation pass.
    """
    date: str                           # YYYY-MM-DD

    # Structured events
    news: list[NewsEvent] = field(default_factory=list)
    entertainment: list[EntertainmentEvent] = field(default_factory=list)
    sports: list[SportResult] = field(default_factory=list)
    prices: Optional[CommoditySnapshot] = None
    weather_notable: list[str] = field(default_factory=list)    # only notable events
    calendar: list[str] = field(default_factory=list)           # holidays, ramadan, etc.
    trending: list[TrendingQuery] = field(default_factory=list)

    # Raw social media posts (the gold — real Egyptian colloquial)
    youtube_comments: list[SocialPost] = field(default_factory=list)
    telegram_messages: list[SocialPost] = field(default_factory=list)
    reddit_posts: list[SocialPost] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "DayRecord":
        return cls(
            date=d["date"],
            news=[NewsEvent(**n) for n in d.get("news", [])],
            entertainment=[EntertainmentEvent(**e) for e in d.get("entertainment", [])],
            sports=[SportResult(**s) for s in d.get("sports", [])],
            prices=CommoditySnapshot(**d["prices"]) if d.get("prices") else None,
            weather_notable=d.get("weather_notable", []),
            calendar=d.get("calendar", []),
            trending=[TrendingQuery(**t) for t in d.get("trending", [])],
            youtube_comments=[SocialPost(**p) for p in d.get("youtube_comments", [])],
            telegram_messages=[SocialPost(**p) for p in d.get("telegram_messages", [])],
            reddit_posts=[SocialPost(**p) for p in d.get("reddit_posts", [])],
        )

    @classmethod
    def from_json(cls, line: str) -> "DayRecord":
        return cls.from_dict(json.loads(line))


# ── Corpus I/O helpers ───────────────────────────────────────────────────────

import pathlib

CORPUS_DIR = pathlib.Path(__file__).parents[2] / "data" / "corpus"
RAW_DIR = pathlib.Path(__file__).parents[2] / "data" / "raw"


def corpus_path(year: int) -> pathlib.Path:
    """Path to the JSONL file for a given year."""
    return CORPUS_DIR / f"egypt_daily_{year}.jsonl"


def raw_path(source: str, year: int) -> pathlib.Path:
    """Path to raw data directory for a source/year."""
    p = RAW_DIR / source / str(year)
    p.mkdir(parents=True, exist_ok=True)
    return p


def append_day(record: DayRecord):
    """Append a DayRecord to the appropriate year file."""
    year = int(record.date[:4])
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    path = corpus_path(year)
    with open(path, "a", encoding="utf-8") as f:
        f.write(record.to_json() + "\n")


def load_year(year: int) -> list[DayRecord]:
    """Load all DayRecords for a year."""
    path = corpus_path(year)
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(DayRecord.from_json(line))
    return records
