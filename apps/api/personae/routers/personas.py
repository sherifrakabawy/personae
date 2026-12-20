# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Personas router — sample personas and generate Facebook profiles.

Endpoints:
    POST /personas/sample   → list of PersonaProfile dicts
    POST /personas/profile  → single FacebookProfile dict (LLM, disk-cached)
"""
import os
import sys
import pathlib
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

# Make packages/ importable when running inside apps/api/
_monorepo = pathlib.Path(__file__).parents[4]
if str(_monorepo) not in sys.path:
    sys.path.insert(0, str(_monorepo))

from packages.persona_core.sampler  import sample_personas, apply_engagement_gate
from packages.persona_core.profiler import generate_facebook_profile
from packages.persona_core.schema   import PersonaProfile

logger = logging.getLogger(__name__)
router = APIRouter()

_API_KEY = (
    os.environ.get("ANTHROPIC_API_KEY")
    or os.environ.get("CUSTOM_LLM_API_KEY")
    or ""
)


# ── Request / response models ─────────────────────────────────────────────────

class SampleRequest(BaseModel):
    n: int = Field(100, ge=1, le=100_000, description="Number of personas to sample")
    country: str = Field("eg", description="ISO-3166-1 alpha-2 country code")
    seed: int = Field(42)
    apply_gate: bool = Field(
        False,
        description="If true, add will_react/will_comment/will_share fields to each persona",
    )


class ProfileRequest(BaseModel):
    age: str = Field(..., description="Age band: 18-34 | 35-54 | 55+")
    gender: str = Field(..., description="male | female")
    residence: str = Field(..., description="urban | rural")
    education: str = Field(..., description="none | primary | secondary | tertiary")
    wealth_tier: str = Field(..., description="low | lower_middle | upper_middle | high")
    country: str = Field("eg")
    city: Optional[str] = None
    marital_status: Optional[str] = None
    occupation: Optional[str] = None
    seed: int = Field(42)
    model: str = Field("claude-sonnet-4-6")
    use_cache: bool = Field(True)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/sample")
async def sample(req: SampleRequest):
    """
    Sample N census-weighted personas.

    Returns a list of persona dicts.  Pass apply_gate=true to add
    will_react / will_comment / will_share engagement flags.
    """
    personas = sample_personas(req.n, country=req.country, seed=req.seed)
    if req.apply_gate:
        return apply_engagement_gate(personas, seed=req.seed)
    return [p.as_dict() for p in personas]


@router.post("/profile")
async def profile(req: ProfileRequest):
    """
    Generate (or load from disk cache) a rich FacebookProfile for the given persona spec.

    Requires ANTHROPIC_API_KEY in the environment.
    The result is cached to output/profile_cache/ keyed by segment + seed,
    so repeated calls with the same spec are instant.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    persona = PersonaProfile(
        id          = 0,
        seed        = req.seed,
        age         = req.age,
        gender      = req.gender,
        residence   = req.residence,
        education   = req.education,
        wealth_tier = req.wealth_tier,
        country     = req.country,
        city        = req.city,
        marital_status = req.marital_status,
        occupation  = req.occupation,
    )

    try:
        import dataclasses
        fp = await generate_facebook_profile(
            persona,
            api_key   = _API_KEY,
            model     = req.model,
            use_cache = req.use_cache,
        )
        return dataclasses.asdict(fp)
    except Exception as exc:
        logger.exception("Profile generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Profile generation failed: {exc}")
