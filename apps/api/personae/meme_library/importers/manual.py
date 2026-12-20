# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Manual JSON seed importer.

Reads a JSON file (list of meme objects) and upserts into the meme library.
Each entry may include pre-filled tags/description (skips LLM tagging) or
just an image URL (queued for LLM tagging).

Expected JSON schema per entry (all fields except image_url optional):
{
  "image_url": "https://...",
  "title": "...",
  "description": "...",       # if present, skips LLM tagging
  "tags": ["economy", ...],
  "cultural_context": "...",
  "source_likes": 12000,
  "source_shares": 4500,
  "source_comments": 800,
  "source_platform": "facebook",
  "source_url": "https://www.facebook.com/...",
  "source_page": "Fekra مصرية",
  "top_text_suggestion": "...",
  "bottom_text_suggestion": "..."
}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Union

from sqlmodel.ext.asyncio.session import AsyncSession

from personae.db.models import Meme
from personae.meme_library import store

log = logging.getLogger(__name__)


async def import_from_file(
    session: AsyncSession,
    path: Union[str, Path],
    country: str,
    skip_existing: bool = True,
) -> dict:
    """
    Import memes from *path* (JSON file) into the library for *country*.

    Returns {"added": N, "skipped": N, "errors": N}.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("JSON file must be a list of meme objects")

    added = skipped = errors = 0

    for entry in data:
        try:
            image_url = entry.get("image_url")
            if not image_url:
                log.warning("Skipping entry with no image_url: %s", entry.get("title"))
                errors += 1
                continue

            if skip_existing:
                # Check if URL already in DB
                from sqlalchemy import select
                stmt = select(Meme).where(Meme.image_url == image_url, Meme.country == country)
                result = await session.execute(stmt)
                if result.scalar_one_or_none() is not None:
                    skipped += 1
                    continue

            has_tags = bool(entry.get("tags") or entry.get("description"))

            await store.add_meme(
                session=session,
                country=country,
                image_url=image_url,
                title=entry.get("title"),
                description=entry.get("description", ""),
                tags=entry.get("tags", []),
                cultural_context=entry.get("cultural_context"),
                source_likes=int(entry.get("source_likes", 0)),
                source_shares=int(entry.get("source_shares", 0)),
                source_comments=int(entry.get("source_comments", 0)),
                source_platform=entry.get("source_platform", "manual"),
                source_url=entry.get("source_url"),
                source_page=entry.get("source_page"),
                top_text_suggestion=entry.get("top_text_suggestion"),
                bottom_text_suggestion=entry.get("bottom_text_suggestion"),
                tagging_status="complete" if has_tags else "pending",
            )
            added += 1

        except Exception as exc:
            log.error("Error importing meme entry: %s — %s", entry.get("image_url"), exc)
            errors += 1

    # Recalculate engagement scores after bulk import
    if added > 0:
        await store.recalculate_engagement_scores(session, country)

    return {"added": added, "skipped": skipped, "errors": errors}


async def import_from_list(
    session: AsyncSession,
    entries: list[dict],
    country: str,
    skip_existing: bool = True,
) -> dict:
    """Import from an in-memory list (same schema as JSON file)."""
    import tempfile, json as _json
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", encoding="utf-8", delete=False) as f:
        _json.dump(entries, f)
        tmp_path = f.name
    return await import_from_file(session, tmp_path, country, skip_existing)
