# SPDX-License-Identifier: AGPL-3.0-or-later
"""Topic data schema."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Topic:
    """
    A single topic for persona post generation.

    title:           Short headline (1 line) — passed directly to the LLM.
    summary:         2-3 sentence description for richer context.
    source:          Where this topic came from ("rss:masrawy", "gdelt", "manual").
    country:         ISO country code this topic is relevant to.
    language:        "ar" | "en" | "fr" etc.
    relevance_score: 0.0–1.0 for weighted sampling (higher = more likely to be picked).
    tags:            Topic category tags e.g. ["economy", "politics"].
    fetched_at:      ISO timestamp of when this was fetched.
    """
    title: str
    summary: str = ""
    source: str = "manual"
    country: str = "eg"
    language: str = "ar"
    relevance_score: float = 1.0
    tags: list[str] = field(default_factory=list)
    fetched_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "title":           self.title,
            "summary":         self.summary,
            "source":          self.source,
            "country":         self.country,
            "language":        self.language,
            "relevance_score": self.relevance_score,
            "tags":            self.tags,
            "fetched_at":      self.fetched_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Topic":
        return cls(
            title           = d["title"],
            summary         = d.get("summary", ""),
            source          = d.get("source", "manual"),
            country         = d.get("country", "eg"),
            language        = d.get("language", "ar"),
            relevance_score = float(d.get("relevance_score", 1.0)),
            tags            = d.get("tags", []),
            fetched_at      = d.get("fetched_at", datetime.now(timezone.utc).isoformat()),
        )
