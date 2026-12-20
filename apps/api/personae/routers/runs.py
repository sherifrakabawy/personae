# SPDX-License-Identifier: AGPL-3.0-or-later
import asyncio
import logging
import json
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from personae.db.session import get_session
from personae.db.models import SimulationRun
from personae.schemas.run import RunCreate, RunRead
from personae.config import DEV_MODE

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("", response_model=RunRead, status_code=201)
async def create_run(
    payload: RunCreate,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    run = SimulationRun(
        survey_id=payload.survey_id,
        cohort_id=payload.cohort_id,
        llm_config=payload.llm_config.model_dump(),
        input_mode=payload.input_mode,
        status="queued",
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    run_id = str(run.id)

    if DEV_MODE:
        # Run inline as a FastAPI background task — no Redis/Celery required
        logger.info("DEV_MODE: running simulation %s inline", run_id)
        from personae.tasks.simulation import _run_async
        background_tasks.add_task(_run_async, run_id)
    else:
        try:
            from personae.tasks.simulation import run_simulation
            run_simulation.delay(run_id)
        except Exception as e:
            logger.warning("Could not enqueue Celery task: %s", e)

    return run


@router.get("/{run_id}", response_model=RunRead)
async def get_run(run_id: str, session: AsyncSession = Depends(get_session)):
    run = await session.get(SimulationRun, UUID(run_id))
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.websocket("/{run_id}/progress")
async def run_progress_ws(run_id: str, websocket: WebSocket):
    await websocket.accept()
    from personae.db.session import get_session_context
    try:
        while True:
            async with get_session_context() as session:
                run = await session.get(SimulationRun, UUID(run_id))
            if not run:
                await websocket.send_json({"error": "Run not found"})
                break
            await websocket.send_json({
                "run_id": run_id,
                "status": run.status,
                "progress": run.progress,
            })
            if run.status in ("complete", "failed"):
                break
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()
