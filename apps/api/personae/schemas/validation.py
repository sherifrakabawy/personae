# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Optional
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel


class ValidationReportRead(BaseModel):
    id: UUID
    run_id: UUID
    coverage_score: Optional[float]
    within_agent_consistency: Optional[float]
    inter_agent_variance: Optional[float]
    demographic_correlation_checks: Optional[dict]
    parse_failure_rate: Optional[float]
    calibration_score: Optional[float]
    reliability_flag: Optional[str]
    grounding_provenance: Optional[dict]
    created_at: datetime
