# SPDX-License-Identifier: AGPL-3.0-or-later
import pathlib
import sys

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from personae.db.session import get_session
from personae.db.models import Cohort
from personae.schemas.cohort import CohortCreate, CohortRead

sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
from packages.census.repository import CensusRepository

router = APIRouter()
_census = CensusRepository()


@router.post("", response_model=CohortRead, status_code=201)
async def create_cohort(payload: CohortCreate, session: AsyncSession = Depends(get_session)):
    dimensions = payload.demographic_dimensions or []

    # Auto-populate missing dimensions from census data when country_context is set
    if payload.country_context:
        census_dims = _census.get_dimensions(payload.country_context)
        if census_dims:
            dimensions = _census.merge_dimensions(census_dims, dimensions)

    cohort = Cohort(**{**payload.model_dump(), "demographic_dimensions": dimensions})
    session.add(cohort)
    await session.commit()
    await session.refresh(cohort)
    return cohort


@router.post("/{cohort_id}/personas", status_code=501)
async def upload_personas(cohort_id: str):
    raise HTTPException(status_code=501, detail="Not implemented")
