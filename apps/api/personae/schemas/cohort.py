# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Optional
from uuid import UUID
from pydantic import BaseModel


class CohortCreate(BaseModel):
    name: str
    size: int
    sampling_strategy: str = "census_weighted"
    demographic_dimensions: Optional[list] = None
    persona_enrichments: Optional[list] = None
    country_context: Optional[str] = None
    custom_pcr: Optional[str] = None
    custom_wss: Optional[str] = None


class CohortRead(CohortCreate):
    id: UUID


class PersonaCreate(BaseModel):
    attributes: dict
    enrichment_text: Optional[str] = None
    seed: int = 0


class PersonaRead(PersonaCreate):
    id: UUID
    cohort_id: UUID
