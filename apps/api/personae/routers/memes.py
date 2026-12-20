# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Meme library API router.

Endpoints:
  GET  /memes                         — list memes
  POST /memes                         — add single meme
  GET  /memes/{id}                    — get one meme
  DELETE /memes/{id}                  — deactivate meme
  POST /memes/{id}/tag                — LLM-tag one meme
  POST /memes/tag-pending             — tag all pending memes
  POST /memes/import/manual           — bulk import from JSON body
  POST /memes/import/facebook         — trigger Apify Facebook fetch
  POST /memes/import/twitter          — trigger Twitter/X fetch
  POST /memes/recalculate-scores/{country} — recompute engagement scores
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlmodel.ext.asyncio.session import AsyncSession

from personae.db.session import get_session
from personae.meme_library import store, tagger
from personae.meme_library.importers import manual as manual_importer

log = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class MemeIn(BaseModel):
    country: str
    image_url: Optional[str] = None
    title: Optional[str] = None
    description: str = ""
    tags: list[str] = []
    cultural_context: Optional[str] = None
    source_likes: int = 0
    source_shares: int = 0
    source_comments: int = 0
    source_platform: str = "manual"
    source_url: Optional[str] = None
    source_page: Optional[str] = None
    top_text_suggestion: Optional[str] = None
    bottom_text_suggestion: Optional[str] = None


class MemeOut(BaseModel):
    id: uuid.UUID
    country: str
    image_url: Optional[str]
    title: Optional[str]
    description: str
    tags: list
    cultural_context: Optional[str]
    engagement_score: float
    source_likes: int
    source_shares: int
    source_comments: int
    source_platform: str
    source_url: Optional[str]
    source_page: Optional[str]
    top_text_suggestion: Optional[str]
    bottom_text_suggestion: Optional[str]
    is_active: bool
    is_safe: bool
    content_flags: list
    tagging_status: str

    model_config = {"from_attributes": True}


class ImportManualIn(BaseModel):
    country: str
    memes: list[dict]
    skip_existing: bool = True
    auto_tag: bool = True   # trigger LLM tagging for entries without tags


class FacebookImportIn(BaseModel):
    country: str
    page_urls: list[str]
    posts_per_page: int = 100
    apify_token: Optional[str] = None
    auto_tag: bool = True


class TwitterImportIn(BaseModel):
    country: str
    queries: Optional[list[str]] = None
    max_results_per_query: int = 50
    bearer_token: Optional[str] = None
    auto_tag: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _tag_pending(country: str) -> dict:
    """Background task: LLM-tag all pending memes for country."""
    from personae.db.session import get_session_context
    async with get_session_context() as session:
        memes = await store.list_memes(session, country=country, tagging_status="pending", limit=500)
        if not memes:
            return {"tagged": 0}

        pairs = [(str(m.id), m.image_url) for m in memes if m.image_url]
        results = await tagger.tag_meme_batch(pairs, concurrency=8)

        tagged = 0
        for m in memes:
            tag_result = results.get(str(m.id))
            if tag_result:
                await store.update_meme_tags(
                    session,
                    m.id,
                    tags=tag_result.get("tags", []),
                    description=tag_result.get("description", ""),
                    cultural_context=tag_result.get("cultural_context"),
                    top_text_suggestion=tag_result.get("top_text_suggestion"),
                    bottom_text_suggestion=tag_result.get("bottom_text_suggestion"),
                    content_flags=tag_result.get("content_flags", []),
                    is_safe=tag_result.get("is_safe", True),
                )
                tagged += 1
            else:
                await store.mark_tagging_failed(session, m.id)

        await store.recalculate_engagement_scores(session, country)
        return {"tagged": tagged, "failed": len(pairs) - tagged}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("", response_model=list[MemeOut])
async def list_memes(
    country: Optional[str] = None,
    tagging_status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    session: AsyncSession = Depends(get_session),
):
    return await store.list_memes(session, country, tagging_status, limit, offset)


@router.post("", response_model=MemeOut, status_code=201)
async def add_meme(body: MemeIn, session: AsyncSession = Depends(get_session)):
    meme = await store.add_meme(session, **body.model_dump())
    return meme


@router.get("/{meme_id}", response_model=MemeOut)
async def get_meme(meme_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    meme = await store.get_meme(session, meme_id)
    if not meme:
        raise HTTPException(404, "Meme not found")
    return meme


@router.delete("/{meme_id}", status_code=204)
async def deactivate_meme(meme_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    from sqlalchemy import update
    from personae.db.models import Meme
    await session.execute(update(Meme).where(Meme.id == meme_id).values(is_active=False))
    await session.commit()


@router.post("/{meme_id}/tag", response_model=MemeOut)
async def tag_one_meme(meme_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    meme = await store.get_meme(session, meme_id)
    if not meme:
        raise HTTPException(404, "Meme not found")
    if not meme.image_url:
        raise HTTPException(400, "Meme has no image_url to tag")

    result = await tagger.tag_meme(meme.image_url)
    if result:
        await store.update_meme_tags(
            session, meme_id,
            tags=result.get("tags", []),
            description=result.get("description", ""),
            cultural_context=result.get("cultural_context"),
            top_text_suggestion=result.get("top_text_suggestion"),
            bottom_text_suggestion=result.get("bottom_text_suggestion"),
            content_flags=result.get("content_flags", []),
            is_safe=result.get("is_safe", True),
        )
    else:
        await store.mark_tagging_failed(session, meme_id)

    return await store.get_meme(session, meme_id)


@router.post("/tag-pending")
async def tag_all_pending(
    country: str,
    background_tasks: BackgroundTasks,
):
    background_tasks.add_task(_tag_pending, country)
    return {"status": "queued", "message": f"LLM tagging queued for country={country}"}


@router.post("/import/manual")
async def import_manual(
    body: ImportManualIn,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    result = await manual_importer.import_from_list(
        session, body.memes, body.country, body.skip_existing
    )
    if body.auto_tag and result["added"] > 0:
        background_tasks.add_task(_tag_pending, body.country)
        result["tagging"] = "queued"
    return result


class WebScrapeIn(BaseModel):
    country: str
    # Sources: google_cse (needs GOOGLE_CSE_KEY+CX), serpapi (needs SERPAPI_KEY),
    #          bing (headless, works), pinterest (headless), google (headless, often blocked)
    sources: list[str] = ["google_cse", "serpapi", "bing", "pinterest"]
    max_per_source: int = 100
    auto_tag: bool = True


@router.post("/import/web")
async def import_web(
    body: WebScrapeIn,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """Scrape Egyptian memes from Google Images, Bing, Pinterest using headless browser."""
    try:
        from personae.meme_library.importers.web_scraper import fetch_egyptian_memes
        entries = await fetch_egyptian_memes(
            max_per_source=body.max_per_source,
            sources=body.sources,
        )
    except Exception as e:
        raise HTTPException(500, f"Web scrape failed: {e}")

    result = await manual_importer.import_from_list(session, entries, body.country, skip_existing=True)
    if body.auto_tag and result["added"] > 0:
        background_tasks.add_task(_tag_pending, body.country)
        result["tagging"] = "queued"
    return result


@router.post("/import/facebook")
async def import_facebook(
    body: FacebookImportIn,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    try:
        from personae.meme_library.importers.apify import fetch_facebook_page_memes
        entries = await fetch_facebook_page_memes(
            body.page_urls, body.posts_per_page, body.apify_token
        )
    except RuntimeError as e:
        raise HTTPException(400, str(e))

    result = await manual_importer.import_from_list(session, entries, body.country, skip_existing=True)
    if body.auto_tag and result["added"] > 0:
        background_tasks.add_task(_tag_pending, body.country)
        result["tagging"] = "queued"
    return result


@router.post("/import/twitter")
async def import_twitter(
    body: TwitterImportIn,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    try:
        from personae.meme_library.importers.twitter import fetch_twitter_memes
        entries = await fetch_twitter_memes(body.queries, body.max_results_per_query, body.bearer_token)
    except RuntimeError as e:
        raise HTTPException(400, str(e))

    result = await manual_importer.import_from_list(session, entries, body.country, skip_existing=True)
    if body.auto_tag and result["added"] > 0:
        background_tasks.add_task(_tag_pending, body.country)
        result["tagging"] = "queued"
    return result


@router.post("/retag-all/{country}")
async def retag_all(country: str, background_tasks: BackgroundTasks):
    """Reset ALL memes to pending and re-tag them (picks up new safety filter)."""
    from sqlalchemy import update as _upd
    from personae.db.models import Meme
    from personae.db.session import get_session_context

    async with get_session_context() as session:
        await session.execute(
            _upd(Meme).where(Meme.country == country).values(tagging_status="pending")
        )
        await session.commit()

    background_tasks.add_task(_tag_pending, country)
    return {"status": "queued", "message": f"All memes reset to pending and re-tagging queued for {country}"}


@router.post("/recalculate-scores/{country}")
async def recalculate(country: str, session: AsyncSession = Depends(get_session)):
    await store.recalculate_engagement_scores(session, country)
    total = await store.count_memes(session, country)
    return {"status": "ok", "country": country, "memes_rescored": total}
