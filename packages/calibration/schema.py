# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Data schemas for the calibration pipeline.

PostSample is the canonical intermediate format — both the Graph API collector
and the manual JSON loader produce lists of PostSample objects.  The analyzer
consumes PostSamples and produces a CalibrationResult.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CommentSample:
    """A single comment (or reply) scraped from a public post."""
    text: str
    reply_count: int = 0
    replies: list["CommentSample"] = field(default_factory=list)


@dataclass
class PostSample:
    """
    A single public Facebook post with its engagement data.

    Manual JSON export format (one object per post):
    {
        "id":       "page_123456789",
        "message":  "Post text here",
        "reactions": {
            "like": 120, "love": 45, "haha": 30,
            "wow": 10,   "sad": 5,   "angry": 3
        },
        "comments": [
            {
                "message": "Comment text",
                "replies": [{"message": "Reply text"}]
            }
        ]
    }

    The Graph API collector produces the same shape.
    """
    id: str
    message: str
    reactions: dict[str, int] = field(default_factory=dict)
    # reactions keys: like | love | haha | wow | sad | angry
    comments: list[CommentSample] = field(default_factory=list)

    @property
    def total_reactions(self) -> int:
        return sum(self.reactions.values())

    @property
    def total_comments(self) -> int:
        return len(self.comments)

    @property
    def total_replies(self) -> int:
        return sum(len(c.replies) for c in self.comments)


@dataclass
class CalibrationResult:
    """
    Empirically measured engagement metrics for a country.
    Written into the quantitative fields of CulturalRegister.
    """
    country: str

    # ── Quantitative engagement metrics ──────────────────────────────────────
    emoji_weights: dict[str, float] = field(default_factory=dict)
    """Normalised emoji distribution across all sampled posts."""

    react_rate: Optional[float] = None
    """
    Estimated fraction of exposed audience that reacts.
    Approximated as total_reactions / (total_reactions + total_views_proxy).
    Note: exact reach data is not available from public API — this is a proxy.
    When unavailable, set to None and the existing register value is preserved.
    """

    comment_rate: float = 0.0
    """Comments per reaction (proxy for comment propensity)."""

    reply_rate: float = 0.0
    """Fraction of comments that have at least one reply."""

    # ── Qualitative signals (for researcher review, not auto-applied) ─────────
    code_switch_rate: float = 0.0
    """Fraction of comments containing Latin-script words."""

    avg_comment_length_words: float = 0.0
    """Mean word count of comments."""

    top_openers: list[tuple[str, int]] = field(default_factory=list)
    """Most frequent comment-opening words, sorted by frequency. (word, count)"""

    avoid_openers: list[str] = field(default_factory=list)
    """Openers appearing so frequently they should be avoided for variety."""

    # ── Provenance ────────────────────────────────────────────────────────────
    n_posts: int = 0
    n_comments: int = 0
    n_reactions: int = 0
    source: str = "unknown"
    """'graph_api' | 'manual_export' | description of dataset"""
