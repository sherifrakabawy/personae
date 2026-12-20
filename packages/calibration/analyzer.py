# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Analyzer — computes CalibrationResult metrics from a list of PostSamples.

All computation is pure Python (no LLM calls, no network).
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Optional

from .schema import CalibrationResult, PostSample

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

# Regex: any run of Latin-script characters (detects code-switching)
_LATIN_RE = re.compile(r'[a-zA-Z]{2,}')

# Stop words to exclude from opener analysis
_OPENER_STOPWORDS = {
    "the", "a", "an", "is", "in", "on", "at", "to", "of", "and", "or",
    "this", "that", "it", "i", "he", "she", "they", "we", "you",
    "ان", "في", "على", "من", "الى", "هذا", "هذه", "هو", "هي",
}

# Openers to flag as "avoid" if they appear in >N% of comments
_AVOID_THRESHOLD = 0.08   # 8% of comments start with this → add to avoid list


def analyze(
    posts: list[PostSample],
    country: str,
    source: str = "unknown",
    min_posts: int = 10,
) -> Optional[CalibrationResult]:
    """
    Compute CalibrationResult from a list of PostSamples.

    Args:
        posts:     List of PostSample objects (from collector).
        country:   ISO country code (stored in result for reference).
        source:    Description of data source (stored for provenance).
        min_posts: Minimum posts required for a valid calibration.
                   Returns None if fewer posts are available.

    Returns:
        CalibrationResult, or None if insufficient data.
    """
    posts = [p for p in posts if p.message]
    if len(posts) < min_posts:
        logger.warning(
            "Only %d posts available (minimum %d required). "
            "Returning None — register will not be updated.",
            len(posts), min_posts,
        )
        return None

    all_comments: list[str] = []
    for p in posts:
        for c in p.comments:
            if c.text:
                all_comments.append(c.text)
            for r in c.replies:
                if r.text:
                    all_comments.append(r.text)

    result = CalibrationResult(country=country, source=source)
    result.n_posts     = len(posts)
    result.n_comments  = sum(p.total_comments for p in posts)
    result.n_reactions = sum(p.total_reactions for p in posts)

    # ── Emoji distribution ────────────────────────────────────────────────────
    result.emoji_weights = _compute_emoji_weights(posts)

    # ── Comment rate (comments per reaction) ──────────────────────────────────
    if result.n_reactions > 0:
        result.comment_rate = round(result.n_comments / result.n_reactions, 4)

    # ── Reply rate (fraction of comments with ≥1 reply) ──────────────────────
    comments_with_replies = sum(
        1 for p in posts for c in p.comments if c.replies
    )
    if result.n_comments > 0:
        result.reply_rate = round(comments_with_replies / result.n_comments, 4)

    # ── Code-switch rate ──────────────────────────────────────────────────────
    result.code_switch_rate = _compute_code_switch_rate(all_comments)

    # ── Comment length ────────────────────────────────────────────────────────
    result.avg_comment_length_words = _compute_avg_length(all_comments)

    # ── Opener analysis ───────────────────────────────────────────────────────
    result.top_openers, result.avoid_openers = _compute_openers(
        all_comments, n_comments=result.n_comments
    )

    logger.info(
        "Calibration complete for %s: %d posts, %d comments, %d reactions",
        country, result.n_posts, result.n_comments, result.n_reactions,
    )
    return result


# ── Private helpers ───────────────────────────────────────────────────────────

def _compute_emoji_weights(posts: list[PostSample]) -> dict[str, float]:
    """Compute normalised emoji reaction distribution across all posts."""
    totals: Counter = Counter()
    for p in posts:
        for emoji, count in p.reactions.items():
            totals[emoji] += count

    grand_total = sum(totals.values())
    if grand_total == 0:
        return {"like": 0.22, "love": 0.25, "haha": 0.10,
                "wow": 0.15, "sad": 0.18, "angry": 0.10}

    keys = ["like", "love", "haha", "wow", "sad", "angry"]
    raw  = {k: totals.get(k, 0) / grand_total for k in keys}

    # Normalise to ensure sum == 1.0 exactly (floating-point safety)
    total = sum(raw.values())
    return {k: round(v / total, 4) for k, v in raw.items()}


def _compute_code_switch_rate(comments: list[str]) -> float:
    """Fraction of comments containing at least one Latin-script word (≥2 chars)."""
    if not comments:
        return 0.0
    switched = sum(1 for c in comments if _LATIN_RE.search(c))
    return round(switched / len(comments), 4)


def _compute_avg_length(comments: list[str]) -> float:
    """Mean word count across all comment texts."""
    if not comments:
        return 0.0
    lengths = [len(c.split()) for c in comments if c.strip()]
    return round(sum(lengths) / len(lengths), 1) if lengths else 0.0


def _compute_openers(
    comments: list[str],
    n_comments: int,
) -> tuple[list[tuple[str, int]], list[str]]:
    """
    Extract the most common comment-opening words/phrases.

    Returns:
        top_openers:   List of (word, count) sorted by frequency, top 20.
        avoid_openers: Words appearing in >_AVOID_THRESHOLD of comments.
    """
    opener_counts: Counter = Counter()

    for comment in comments:
        text = comment.strip()
        if not text:
            continue
        # First word (strip punctuation)
        first_word = re.split(r'[\s،,،؟?!.]+', text)[0].strip()
        if first_word and first_word.lower() not in _OPENER_STOPWORDS and len(first_word) > 1:
            opener_counts[first_word] += 1

        # First two-word phrase
        words = text.split()
        if len(words) >= 2:
            phrase = f"{words[0]} {words[1]}"
            # Only keep phrase if first word alone is not already dominant
            opener_counts[phrase] += 1

    top_openers = opener_counts.most_common(20)

    # Flag single-word openers that are too dominant
    avoid = [
        word for word, count in opener_counts.most_common(10)
        if len(word.split()) == 1 and n_comments > 0
        and count / n_comments > _AVOID_THRESHOLD
    ]

    return top_openers, avoid
