# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Post Reactions router — simulate persona reactions to social media posts."""
import asyncio
import logging
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.session import get_session
from personae.db.models import PostReactionJob, PostReactionResult
from personae.schemas.reactions import (
    PostReactionJobCreate,
    PostReactionJobRead,
    PostReactionResultRead,
    PostReactionResultsPage,
)
from personae.config import DEV_MODE

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("", response_model=PostReactionJobRead, status_code=201)
async def create_reaction_job(
    payload: PostReactionJobCreate,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    job = PostReactionJob(
        cohort_id=payload.cohort_id,
        post_text=payload.post_text,
        post_image_url=payload.post_image_url,
        post_image_base64=payload.post_image_base64,
        platform=payload.platform,
        llm_config=payload.llm_config.model_dump(),
        status="queued",
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)

    job_id = str(job.id)

    if DEV_MODE:
        logger.info("DEV_MODE: running reaction job %s inline", job_id)
        from personae.tasks.reactions import _run_async
        background_tasks.add_task(_run_async, job_id)
    else:
        try:
            from personae.tasks.reactions import run_reaction_job
            run_reaction_job.delay(job_id)
        except Exception as exc:
            logger.warning("Could not enqueue Celery task: %s", exc)

    return job


@router.get("/{job_id}", response_model=PostReactionJobRead)
async def get_reaction_job(job_id: str, session: AsyncSession = Depends(get_session)):
    try:
        uid = UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Reaction job not found")
    job = await session.get(PostReactionJob, uid)
    if not job:
        raise HTTPException(status_code=404, detail="Reaction job not found")
    return job


@router.get("/{job_id}/results", response_model=PostReactionResultsPage)
async def get_reaction_results(job_id: str, session: AsyncSession = Depends(get_session)):
    job = await session.get(PostReactionJob, UUID(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="Reaction job not found")
    stmt = select(PostReactionResult).where(PostReactionResult.job_id == UUID(job_id))
    results = (await session.execute(stmt)).scalars().all()
    return PostReactionResultsPage(
        job_id=UUID(job_id),
        status=job.status,
        total=len(results),
        results=[PostReactionResultRead.model_validate(r, from_attributes=True) for r in results],
    )


@router.websocket("/{job_id}/progress")
async def reaction_job_progress_ws(job_id: str, websocket: WebSocket):
    await websocket.accept()
    from personae.db.session import get_session_context
    try:
        while True:
            async with get_session_context() as session:
                job = await session.get(PostReactionJob, UUID(job_id))
            if not job:
                await websocket.send_json({"error": "Reaction job not found"})
                break
            await websocket.send_json({
                "job_id": job_id,
                "status": job.status,
                "progress": job.progress,
            })
            if job.status in ("complete", "failed"):
                break
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()
