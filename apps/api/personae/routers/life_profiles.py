# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Life profile endpoints.

GET  /life-profiles/                   — list all cached profiles (disk + DB)
GET  /life-profiles/{country}/{segment} — retrieve a specific profile
POST /life-profiles/generate            — trigger background generation for country/segment(s)
"""
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()

# Ensure packages/ importable
sys.path.insert(0, str(Path(__file__).parents[4]))


class GenerateProfilesRequest(BaseModel):
    countries: list[str]          # ISO codes, e.g. ["NG", "KE"]
    segments: Optional[list[str]] = None   # e.g. ["urban_18_34"] — None = all 6
    model: str = "gpt-4o"
    temperature: float = 0.2
    force_regenerate: bool = False


@router.get("")
async def list_profiles():
    """List all cached life profiles from disk."""
    from packages.life_sim.generator import PROFILES_DIR

    profiles = []
    for path in sorted(PROFILES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text())
            profiles.append({
                "file": path.name,
                "country_iso": data.get("country_iso"),
                "segment_key": data.get("segment_key"),
                "segment_description": data.get("segment_description"),
                "persona_archetype": data.get("persona_archetype"),
                "generated_at": data.get("generated_at"),
                "llm_model_used": data.get("llm_model_used"),
            })
        except Exception:
            profiles.append({"file": path.name, "error": "parse_error"})

    return {"count": len(profiles), "profiles": profiles}


@router.get("/{country_iso}/{segment_key}")
async def get_profile(country_iso: str, segment_key: str):
    """Retrieve a cached life profile by country ISO and segment key."""
    from packages.life_sim.generator import load_cached_profile

    profile = load_cached_profile(country_iso.upper(), segment_key)
    if not profile:
        raise HTTPException(
            status_code=404,
            detail=f"No cached profile for {country_iso.upper()}/{segment_key}. "
                   f"Generate it first via POST /life-profiles/generate.",
        )
    return profile


@router.post("/generate", status_code=202)
async def generate_profiles(
    payload: GenerateProfilesRequest,
    background_tasks: BackgroundTasks,
):
    """
    Trigger background generation of SegmentLifeProfiles for one or more countries.
    Returns immediately with a job summary; generation runs in the background.
    """
    from packages.wss.fetchers.llm_synthesis import STANDARD_SEGMENTS, build_segment_key

    _COUNTRY_NAMES = {
        "NG": "Nigeria", "KE": "Kenya", "ZA": "South Africa",
        "GH": "Ghana", "ET": "Ethiopia", "EG": "Egypt",
        "US": "United States", "GB": "United Kingdom",
        "DE": "Germany", "FR": "France", "IN": "India",
        "BR": "Brazil", "MX": "Mexico", "ID": "Indonesia",
    }

    targets = []
    for iso in payload.countries:
        iso = iso.upper()
        name = _COUNTRY_NAMES.get(iso, iso)
        for residence, age_band, description in STANDARD_SEGMENTS:
            key = build_segment_key(residence, age_band)
            if payload.segments and key not in payload.segments:
                continue
            targets.append((iso, name, key, description))

    if not targets:
        raise HTTPException(status_code=400, detail="No matching segments found.")

    llm_config = {"model": payload.model, "temperature": payload.temperature}

    async def _generate_all():
        import asyncio
        from packages.life_sim.generator import generate_and_cache_profile, PROFILES_DIR

        sem = asyncio.Semaphore(3)
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)

        async def _one(iso, name, key, desc):
            async with sem:
                try:
                    await generate_and_cache_profile(
                        country_iso=iso,
                        country_name=name,
                        segment_key=key,
                        segment_description=desc,
                        llm_config=llm_config,
                        force_regenerate=payload.force_regenerate,
                    )
                    logger.info("Life profile generated: %s/%s", iso, key)
                except Exception as exc:
                    logger.error("Life profile failed: %s/%s — %s", iso, key, exc)

        await asyncio.gather(*[_one(*t) for t in targets])

    background_tasks.add_task(_generate_all)

    return {
        "status": "accepted",
        "message": f"Generating {len(targets)} profile(s) in the background.",
        "targets": [
            {"country_iso": iso, "segment_key": key}
            for iso, _, key, _ in targets
        ],
    }
