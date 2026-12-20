# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Optional
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel


class ResponseRead(BaseModel):
    id: UUID
    run_id: UUID
    persona_id: UUID
    question_id: UUID
    raw_llm_output: str
    parsed_value: Optional[dict]
    token_count: int
    parse_status: str
    created_at: datetime


class ResultsPage(BaseModel):
    run_id: UUID
    total: int
    responses: list[ResponseRead]
