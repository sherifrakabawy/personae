# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""FastAPI application entry point."""
import logging
import pathlib
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlmodel import SQLModel

import personae.db.session as _db_session
from personae.routers import surveys, cohorts, runs, results, exports, pcr, wss, artefacts, life_profiles, reactions, personas, chat, social_personas, feed, memes

_logger = logging.getLogger("personae.main")
_monorepo = pathlib.Path(__file__).parents[3]


# ── M4 Daily Timeline Cron ────────────────────────────────────────────────────

_scheduler = None


def _setup_timeline_cron():
    """Set up APScheduler to run the daily timeline at 06:00 Cairo time."""
    global _scheduler
    try:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from apscheduler.triggers.cron import CronTrigger
        import asyncio

        async def _run_daily_timeline():
            from datetime import date
            _logger.info("⏰ Daily timeline cron triggered for %s", date.today().isoformat())
            try:
                from packages.timeline.runner import DailyTimelineRunner
                runner = DailyTimelineRunner(
                    personas_dir=_monorepo / "output" / "personas_100",
                    timeline_dir=_monorepo / "output" / "timeline",
                )
                summary = await runner.run_day(date.today().isoformat())
                _logger.info(
                    "✅ Timeline complete: %d processed, avg mood %.3f, %d significant",
                    summary["processed"], summary["avg_valence"], summary["significant_days"],
                )
            except Exception as exc:
                _logger.error("❌ Timeline cron failed: %s", exc, exc_info=True)

        _scheduler = AsyncIOScheduler()
        _scheduler.add_job(
            _run_daily_timeline,
            CronTrigger(hour=6, minute=0, timezone="Africa/Cairo"),
            id="daily_timeline",
            name="M4 Daily Timeline",
            replace_existing=True,
        )
        _scheduler.start()
        _logger.info("📅 M4 timeline cron scheduled: daily at 06:00 Cairo time")
    except Exception as exc:
        _logger.warning("APScheduler setup failed (timeline will not auto-run): %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Look up engine via module reference so tests can swap it via db_session_module.engine
    async with _db_session.engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    _setup_timeline_cron()
    yield
    if _scheduler:
        _scheduler.shutdown(wait=False)


app = FastAPI(
    title="Personae API",
    version="0.1.0",
    description="Synthetic survey simulation platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(surveys.router, prefix="/surveys", tags=["surveys"])
app.include_router(cohorts.router, prefix="/cohorts", tags=["cohorts"])
app.include_router(runs.router, prefix="/runs", tags=["runs"])
app.include_router(results.router, prefix="/runs", tags=["results"])
app.include_router(exports.router, prefix="/runs", tags=["exports"])
app.include_router(artefacts.router, prefix="/runs", tags=["artefacts"])
app.include_router(pcr.router, prefix="/pcr", tags=["pcr"])
app.include_router(wss.router, prefix="/wss", tags=["wss"])
app.include_router(life_profiles.router, prefix="/life-profiles", tags=["life-profiles"])
app.include_router(reactions.router, prefix="/reactions", tags=["reactions"])
app.include_router(personas.router,  prefix="/personas",  tags=["personas"])
app.include_router(chat.router,      prefix="/chat",      tags=["chat"])
app.include_router(social_personas.router, prefix="/social-personas", tags=["social-personas"])
app.include_router(feed.router,            prefix="/feed",            tags=["feed"])
app.include_router(memes.router,           prefix="/memes",           tags=["memes"])

# Static files — feed UI
_static_dir = pathlib.Path(__file__).parents[1] / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/feed-ui", include_in_schema=False)
async def feed_ui():
    return FileResponse(str(_static_dir / "feed.html"))


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/feed-ui")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "personae-api"}


@app.post("/timeline/run", tags=["timeline"])
async def run_timeline(target_date: str = None):
    """Manually trigger the daily timeline for a specific date (default: today)."""
    from datetime import date
    from fastapi import BackgroundTasks
    target = target_date or date.today().isoformat()

    async def _bg():
        from packages.timeline.runner import DailyTimelineRunner
        runner = DailyTimelineRunner(
            personas_dir=_monorepo / "output" / "personas_100",
            timeline_dir=_monorepo / "output" / "timeline",
        )
        summary = await runner.run_day(target)
        _logger.info("Manual timeline run: %s", summary)

    import asyncio
    asyncio.create_task(_bg())
    return {"status": "accepted", "date": target}
