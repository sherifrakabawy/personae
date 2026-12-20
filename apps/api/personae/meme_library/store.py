# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Meme library store — async DB queries for the Meme table.

Primary entry point for the feed engine: `get_memes_for_topic()` returns
the highest-engagement memes whose tags overlap with the post topic.
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import select, update, func
from sqlmodel.ext.asyncio.session import AsyncSession

from personae.db.models import Meme


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

async def get_memes_for_topic(
    session: AsyncSession,
    country: str,
    topic_keywords: list[str],
    limit: int = 10,
    min_engagement: float = 0.0,
) -> list[Meme]:
    """
    Return up to *limit* active memes for *country* whose tags overlap with
    *topic_keywords*, ordered by engagement_score descending.

    Falls back to top-engagement memes in the country if no tag match.
    """
    if not topic_keywords:
        return await get_top_memes(session, country, limit)

    # Normalise keywords
    kws = [k.lower().strip() for k in topic_keywords if k.strip()]

    stmt = (
        select(Meme)
        .where(
            Meme.country == country,
            Meme.is_active == True,
            Meme.is_safe == True,
            Meme.tagging_status == "complete",
            Meme.engagement_score >= min_engagement,
        )
        .order_by(Meme.engagement_score.desc())
        .limit(200)   # fetch pool then filter in Python for tag overlap
    )
    result = await session.execute(stmt)
    candidates: list[Meme] = list(result.scalars().all())

    def _score(m: Meme) -> float:
        tag_set = {t.lower() for t in (m.tags or [])}
        overlap = sum(1 for k in kws if any(k in t or t in k for t in tag_set))
        return overlap * 10 + m.engagement_score

    ranked = sorted(candidates, key=_score, reverse=True)
    matched = [m for m in ranked if _score(m) > m.engagement_score]  # at least 1 tag hit

    if matched:
        return matched[:limit]

    # Fallback: no tag match — return top engagement
    return ranked[:limit]


async def get_top_memes(
    session: AsyncSession,
    country: str,
    limit: int = 10,
) -> list[Meme]:
    stmt = (
        select(Meme)
        .where(Meme.country == country, Meme.is_active == True, Meme.is_safe == True)
        .order_by(Meme.engagement_score.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_meme(session: AsyncSession, meme_id: uuid.UUID) -> Optional[Meme]:
    return await session.get(Meme, meme_id)


async def list_memes(
    session: AsyncSession,
    country: Optional[str] = None,
    tagging_status: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Meme]:
    stmt = select(Meme)
    if country:
        stmt = stmt.where(Meme.country == country)
    if tagging_status:
        stmt = stmt.where(Meme.tagging_status == tagging_status)
    stmt = stmt.order_by(Meme.engagement_score.desc()).offset(offset).limit(limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def count_memes(session: AsyncSession, country: Optional[str] = None) -> int:
    stmt = select(func.count()).select_from(Meme)
    if country:
        stmt = stmt.where(Meme.country == country)
    result = await session.execute(stmt)
    return result.scalar_one()


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

async def add_meme(
    session: AsyncSession,
    country: str,
    image_url: Optional[str] = None,
    image_local_path: Optional[str] = None,
    title: Optional[str] = None,
    description: str = "",
    tags: Optional[list[str]] = None,
    cultural_context: Optional[str] = None,
    source_likes: int = 0,
    source_shares: int = 0,
    source_comments: int = 0,
    source_platform: str = "manual",
    source_url: Optional[str] = None,
    source_page: Optional[str] = None,
    top_text_suggestion: Optional[str] = None,
    bottom_text_suggestion: Optional[str] = None,
    tagging_status: str = "pending",
) -> Meme:
    meme = Meme(
        country=country,
        image_url=image_url,
        image_local_path=image_local_path,
        title=title,
        description=description,
        tags=tags or [],
        cultural_context=cultural_context,
        source_likes=source_likes,
        source_shares=source_shares,
        source_comments=source_comments,
        source_platform=source_platform,
        source_url=source_url,
        source_page=source_page,
        top_text_suggestion=top_text_suggestion,
        bottom_text_suggestion=bottom_text_suggestion,
        tagging_status=tagging_status,
    )
    session.add(meme)
    await session.commit()
    await session.refresh(meme)
    return meme


async def update_meme_tags(
    session: AsyncSession,
    meme_id: uuid.UUID,
    tags: list[str],
    description: str,
    cultural_context: Optional[str],
    top_text_suggestion: Optional[str],
    bottom_text_suggestion: Optional[str],
    content_flags: Optional[list[str]] = None,
    is_safe: bool = True,
) -> None:
    stmt = (
        update(Meme)
        .where(Meme.id == meme_id)
        .values(
            tags=tags,
            description=description,
            cultural_context=cultural_context,
            top_text_suggestion=top_text_suggestion,
            bottom_text_suggestion=bottom_text_suggestion,
            content_flags=content_flags or [],
            is_safe=is_safe,
            tagging_status="complete",
        )
    )
    await session.execute(stmt)
    await session.commit()


async def mark_tagging_failed(session: AsyncSession, meme_id: uuid.UUID) -> None:
    stmt = update(Meme).where(Meme.id == meme_id).values(tagging_status="failed")
    await session.execute(stmt)
    await session.commit()


async def recalculate_engagement_scores(session: AsyncSession, country: str) -> None:
    """
    Normalise engagement_score (0–1) across all memes in country.
    Score = log1p(likes + 3*shares + 0.5*comments), then min-max scaled.
    """
    stmt = select(Meme).where(Meme.country == country)
    result = await session.execute(stmt)
    memes: list[Meme] = list(result.scalars().all())
    if not memes:
        return

    raw = [math.log1p(m.source_likes + 3 * m.source_shares + 0.5 * m.source_comments)
           for m in memes]
    mn, mx = min(raw), max(raw)
    span = mx - mn or 1.0

    for meme, r in zip(memes, raw):
        meme.engagement_score = round((r - mn) / span, 4)

    await session.commit()
