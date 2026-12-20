# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hot Topics schema — topics with localization layers and lifecycle tracking."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class HotTopic:
    """
    A unified trending topic derived from cross-platform merger.

    slug:             Canonical identifier (e.g. "bread_price_increase_apr_2026")
    title_ar:         Arabic title (primary)
    title_en:         English title (for internal use / logging)
    summary:          2-3 sentence summary
    category:         economic, political, security, religious, sports, entertainment,
                      weather, social, tech, regional, global
    emotional_valence: positive / negative / ambiguous / mixed
    intensity:        0.0 (local noise) → 1.0 (national crisis)
    lifecycle:        emerging / peak / declining / dead
    platforms:        Which platforms this appeared on + per-platform metrics
    affected_demographics: List of demographic segments most affected
    governorates:     List of governorate codes where this topic is locally relevant
                      (empty = national)
    sources:          Source references (topic_pool Topic objects, X posts, etc.)
    first_seen:       When first detected
    last_updated:     Last time metrics were refreshed
    """
    slug: str
    title_ar: str
    title_en: str = ""
    summary: str = ""
    category: str = "general"
    emotional_valence: str = "ambiguous"
    intensity: float = 0.5
    lifecycle: str = "emerging"
    platforms: dict[str, dict] = field(default_factory=dict)
    # e.g. {"x": {"hashtags": ["#الخبز"], "tweet_count": 5400, "sentiment": -0.6},
    #        "facebook": {"post_count": 120, "reaction_count": 45000},
    #        "rss": {"article_count": 15}}
    affected_demographics: list[str] = field(default_factory=list)
    # e.g. ["lower_income", "rural", "women", "cairo"]
    governorates: list[str] = field(default_factory=list)
    # empty = national topic; populated = localized
    region: str = ""            # "national", "cairo", "delta", etc.
    sources: list[str] = field(default_factory=list)
    first_seen: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    last_updated: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def cross_platform_reach(self) -> float:
        """Composite reach score across all platforms (0-1)."""
        score = 0.0
        if "x" in self.platforms:
            tc = self.platforms["x"].get("tweet_count", 0)
            score += min(tc / 10000, 1.0) * 0.3
        if "facebook" in self.platforms:
            rc = self.platforms["facebook"].get("reaction_count", 0)
            score += min(rc / 100000, 1.0) * 0.35
        if "rss" in self.platforms:
            ac = self.platforms["rss"].get("article_count", 0)
            score += min(ac / 20, 1.0) * 0.20
        if "youtube" in self.platforms:
            vc = self.platforms["youtube"].get("view_count", 0)
            score += min(vc / 500000, 1.0) * 0.15
        return min(score, 1.0)

    def to_dict(self) -> dict:
        return {
            "slug": self.slug,
            "title_ar": self.title_ar,
            "title_en": self.title_en,
            "summary": self.summary,
            "category": self.category,
            "emotional_valence": self.emotional_valence,
            "intensity": self.intensity,
            "lifecycle": self.lifecycle,
            "cross_platform_reach": round(self.cross_platform_reach, 3),
            "platforms": self.platforms,
            "affected_demographics": self.affected_demographics,
            "governorates": self.governorates,
            "region": self.region,
            "first_seen": self.first_seen,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HotTopic":
        return cls(
            slug=d["slug"],
            title_ar=d["title_ar"],
            title_en=d.get("title_en", ""),
            summary=d.get("summary", ""),
            category=d.get("category", "general"),
            emotional_valence=d.get("emotional_valence", "ambiguous"),
            intensity=float(d.get("intensity", 0.5)),
            lifecycle=d.get("lifecycle", "emerging"),
            platforms=d.get("platforms", {}),
            affected_demographics=d.get("affected_demographics", []),
            governorates=d.get("governorates", []),
            region=d.get("region", ""),
            sources=d.get("sources", []),
            first_seen=d.get("first_seen", ""),
            last_updated=d.get("last_updated", ""),
        )


@dataclass
class DailyHotTopics:
    """
    Full hot topics output for one day — three localization layers.
    """
    date: str
    national: list[HotTopic] = field(default_factory=list)          # top 20
    regional: dict[str, list[HotTopic]] = field(default_factory=dict)   # region → top 10
    governorate: dict[str, list[HotTopic]] = field(default_factory=dict) # gov_code → top 5

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "national": [t.to_dict() for t in self.national],
            "regional": {
                r: [t.to_dict() for t in topics]
                for r, topics in self.regional.items()
            },
            "governorate": {
                g: [t.to_dict() for t in topics]
                for g, topics in self.governorate.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DailyHotTopics":
        return cls(
            date=d["date"],
            national=[HotTopic.from_dict(t) for t in d.get("national", [])],
            regional={
                r: [HotTopic.from_dict(t) for t in topics]
                for r, topics in d.get("regional", {}).items()
            },
            governorate={
                g: [HotTopic.from_dict(t) for t in topics]
                for g, topics in d.get("governorate", {}).items()
            },
        )
