# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Optional
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 256
    seed: Optional[int] = None


class RunCreate(BaseModel):
    survey_id: UUID
    cohort_id: UUID
    llm_config: LLMConfig
    input_mode: str = "guided"


class RunRead(BaseModel):
    id: UUID
    survey_id: UUID
    cohort_id: UUID
    status: str
    progress: dict
    input_mode: str
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    cost_estimate_usd: Optional[float] = None
