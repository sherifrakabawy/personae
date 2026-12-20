# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Social personas router — persistent synthetic identities for the social network.

Endpoints:
    POST /social-personas/generate          sample N personas, generate profiles, persist
    GET  /social-personas                   list (paginated, filterable)
    GET  /social-personas/{id}              retrieve one by UUID
    DELETE /social-personas/{id}            remove one
"""
import dataclasses
import logging
import os
import sys
import pathlib
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.session import get_session
from personae.db.models import SocialPersona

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

class GenerateRequest(BaseModel):
    n: int = Field(10, ge=1, le=1000, description="Number of personas to generate and persist")
    country: str = Field("eg")
    seed: int = Field(42)
    generate_profiles: bool = Field(
        True,
        description=(
            "If true, call the LLM to generate a full FacebookProfile for each persona "
            "(uses disk cache — repeated calls with the same seed are free). "
            "If false, persist demographics only; profiles can be generated later."
        ),
    )
    model: str = Field("claude-sonnet-4-6")
    profile_concurrency: int = Field(3, ge=1, le=10)


class SocialPersonaRead(BaseModel):
    id: UUID
    seed: int
    age: str
    gender: str
    residence: str
    education: str
    wealth_tier: str
    country: str
    city: Optional[str]
    marital_status: Optional[str]
    occupation: Optional[str]
    facebook_profile: Optional[dict]
    has_profile: bool

    model_config = {"from_attributes": True}

    @classmethod
    def from_orm(cls, row: SocialPersona) -> "SocialPersonaRead":
        return cls(
            id               = row.id,
            seed             = row.seed,
            age              = row.age,
            gender           = row.gender,
            residence        = row.residence,
            education        = row.education,
            wealth_tier      = row.wealth_tier,
            country          = row.country,
            city             = row.city,
            marital_status   = row.marital_status,
            occupation       = row.occupation,
            facebook_profile = row.facebook_profile,
            has_profile      = row.facebook_profile is not None,
        )


class GenerateResponse(BaseModel):
    created: int
    skipped: int           # already existed (same seed + country)
    personas: list[SocialPersonaRead]


class ListResponse(BaseModel):
    total: int
    offset: int
    limit: int
    personas: list[SocialPersonaRead]


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _existing_seeds(session: AsyncSession, country: str, seeds: list[int]) -> set[int]:
    """Return seeds that already have a SocialPersona row for this country."""
    stmt = select(SocialPersona.seed).where(
        SocialPersona.country == country,
        SocialPersona.seed.in_(seeds),  # type: ignore[attr-defined]
    )
    result = await session.execute(stmt)
    return {row for (row,) in result.all()}


def _persona_profile_to_row(p: PersonaProfile, fp_dict: Optional[dict]) -> SocialPersona:
    return SocialPersona(
        seed           = p.seed,
        age            = p.age,
        gender         = p.gender,
        residence      = p.residence,
        education      = p.education,
        wealth_tier    = p.wealth_tier,
        country        = p.country,
        city           = p.city,
        marital_status = p.marital_status,
        occupation     = p.occupation,
        facebook_profile = fp_dict,
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/generate", response_model=GenerateResponse, status_code=201)
async def generate(
    req: GenerateRequest,
    session: AsyncSession = Depends(get_session),
):
    """
    Sample N census-weighted personas, optionally generate Facebook profiles,
    and persist them.  Already-existing personas (same seed + country) are skipped.
    """
    if req.generate_profiles and not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    personas = sample_personas(req.n, country=req.country, seed=req.seed)
    seeds    = [p.seed for p in personas]

    existing = await _existing_seeds(session, req.country, seeds)
    new_personas = [p for p in personas if p.seed not in existing]
    skipped = len(personas) - len(new_personas)

    if not new_personas:
        return GenerateResponse(created=0, skipped=skipped, personas=[])

    # Generate profiles (async, with concurrency limit; uses disk cache)
    fp_by_seed: dict[int, Optional[dict]] = {p.seed: None for p in new_personas}

    if req.generate_profiles:
        import asyncio
        sem = asyncio.Semaphore(req.profile_concurrency)

        async def _gen(p: PersonaProfile):
            async with sem:
                try:
                    fp = await generate_facebook_profile(
                        p, api_key=_API_KEY, model=req.model, use_cache=True
                    )
                    fp_by_seed[p.seed] = dataclasses.asdict(fp)
                except Exception as exc:
                    logger.warning("Profile generation failed for seed=%s: %s", p.seed, exc)

        await asyncio.gather(*[_gen(p) for p in new_personas])

    rows = [_persona_profile_to_row(p, fp_by_seed[p.seed]) for p in new_personas]
    session.add_all(rows)
    await session.commit()
    for row in rows:
        await session.refresh(row)

    return GenerateResponse(
        created  = len(rows),
        skipped  = skipped,
        personas = [SocialPersonaRead.from_orm(r) for r in rows],
    )


@router.get("", response_model=ListResponse)
async def list_personas(
    country:    Optional[str] = Query(None),
    age:        Optional[str] = Query(None),
    gender:     Optional[str] = Query(None),
    residence:  Optional[str] = Query(None),
    wealth_tier: Optional[str] = Query(None),
    has_profile: Optional[bool] = Query(None, description="Filter by whether a Facebook profile exists"),
    offset: int = Query(0, ge=0),
    limit:  int = Query(50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    """List persisted social personas with optional demographic filters."""
    stmt = select(SocialPersona)
    if country:
        stmt = stmt.where(SocialPersona.country == country)
    if age:
        stmt = stmt.where(SocialPersona.age == age)
    if gender:
        stmt = stmt.where(SocialPersona.gender == gender)
    if residence:
        stmt = stmt.where(SocialPersona.residence == residence)
    if wealth_tier:
        stmt = stmt.where(SocialPersona.wealth_tier == wealth_tier)

    all_rows = (await session.execute(stmt)).scalars().all()

    # has_profile filter is done in Python (JSON NULL check varies by DB)
    if has_profile is True:
        all_rows = [r for r in all_rows if r.facebook_profile is not None]
    elif has_profile is False:
        all_rows = [r for r in all_rows if r.facebook_profile is None]

    total = len(all_rows)
    page  = all_rows[offset: offset + limit]

    return ListResponse(
        total    = total,
        offset   = offset,
        limit    = limit,
        personas = [SocialPersonaRead.from_orm(r) for r in page],
    )


class FillProfilesResponse(BaseModel):
    updated: int
    failed: int
    skipped: int


@router.post("/fill-profiles", response_model=FillProfilesResponse)
async def fill_missing_profiles(
    country: Optional[str] = Query(None),
    concurrency: int = Query(5, ge=1, le=10),
    model: str = Query("claude-haiku-4-5-20251001"),
    session: AsyncSession = Depends(get_session),
):
    """
    Generate FacebookProfiles for any SocialPersonas that don't have one yet.
    Safe to call multiple times — skips personas that already have profiles.
    """
    import asyncio
    import dataclasses as dc

    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    stmt = select(SocialPersona)
    if country:
        stmt = stmt.where(SocialPersona.country == country)
    all_rows = (await session.execute(stmt)).scalars().all()
    rows = [r for r in all_rows if not r.facebook_profile]

    if not rows:
        return FillProfilesResponse(updated=0, failed=0, skipped=0)

    sem = asyncio.Semaphore(concurrency)
    updated = 0
    failed = 0

    async def _fill(row: SocialPersona):
        nonlocal updated, failed
        p = PersonaProfile(
            id=0, seed=row.seed, age=row.age, gender=row.gender,
            residence=row.residence, education=row.education,
            wealth_tier=row.wealth_tier, country=row.country,
            city=row.city, marital_status=row.marital_status,
            occupation=row.occupation,
        )
        async with sem:
            try:
                fp = await generate_facebook_profile(p, api_key=_API_KEY, model=model, use_cache=True)
                row.facebook_profile = dc.asdict(fp)
                session.add(row)
                updated += 1
            except Exception as exc:
                logger.warning("Profile generation failed for seed=%s: %s", row.seed, exc)
                failed += 1

    await asyncio.gather(*[_fill(r) for r in rows])
    await session.commit()

    return FillProfilesResponse(updated=updated, failed=failed, skipped=0)


@router.get("/{persona_id}", response_model=SocialPersonaRead)
async def get_persona(
    persona_id: str,
    session: AsyncSession = Depends(get_session),
):
    """Retrieve a single social persona by UUID."""
    try:
        uid = UUID(persona_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Persona not found")
    row = await session.get(SocialPersona, uid)
    if not row:
        raise HTTPException(status_code=404, detail="Persona not found")
    return SocialPersonaRead.from_orm(row)


@router.delete("/{persona_id}", status_code=204)
async def delete_persona(
    persona_id: str,
    session: AsyncSession = Depends(get_session),
):
    """Delete a social persona."""
    try:
        uid = UUID(persona_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Persona not found")
    row = await session.get(SocialPersona, uid)
    if not row:
        raise HTTPException(status_code=404, detail="Persona not found")
    await session.delete(row)
    await session.commit()
