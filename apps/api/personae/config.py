# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Application settings loaded from environment variables."""
import os


def _bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes")


# When True: simulations run inline (asyncio background task) instead of via Celery.
# Set DEV_MODE=true in .env for local development without Redis.
DEV_MODE: bool = _bool("DEV_MODE", default=False)

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "sqlite+aiosqlite:///./personae_dev.db",
)

REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "info").upper()
