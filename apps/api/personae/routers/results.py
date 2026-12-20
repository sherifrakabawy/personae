# SPDX-License-Identifier: AGPL-3.0-or-later
import csv
import io
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.session import get_session
from personae.db.models import Response, SimulationRun
from personae.schemas.results import ResultsPage, ResponseRead

router = APIRouter()


@router.get("/{run_id}/results")
async def get_results(run_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    run = await session.get(SimulationRun, UUID(run_id))
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    stmt = select(Response).where(Response.run_id == UUID(run_id))
    result = await session.execute(stmt)
    responses = result.scalars().all()

    accept = request.headers.get("accept", "application/json")
    if "text/csv" in accept:
        return _responses_as_csv(run_id, responses)

    return ResultsPage(
        run_id=UUID(run_id),
        total=len(responses),
        responses=[ResponseRead.model_validate(r, from_attributes=True) for r in responses],
    )


def _responses_as_csv(run_id: str, responses: list) -> StreamingResponse:
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["id", "run_id", "persona_id", "question_id", "parsed_value", "parse_status", "token_count"],
    )
    writer.writeheader()
    for r in responses:
        writer.writerow({
            "id": str(r.id),
            "run_id": str(r.run_id),
            "persona_id": str(r.persona_id),
            "question_id": str(r.question_id),
            "parsed_value": str(r.parsed_value.get("value") if r.parsed_value else ""),
            "parse_status": r.parse_status,
            "token_count": r.token_count,
        })
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=run_{run_id}_results.csv"},
    )


@router.get("/{run_id}/validation")
async def get_validation(run_id: str, session: AsyncSession = Depends(get_session)):
    from sqlmodel import select
    from personae.db.models import ValidationReport
    stmt = select(ValidationReport).where(ValidationReport.run_id == UUID(run_id))
    result = await session.execute(stmt)
    report = result.scalars().first()
    if not report:
        raise HTTPException(status_code=404, detail="Validation report not found")
    from personae.schemas.validation import ValidationReportRead
    return ValidationReportRead.model_validate(report, from_attributes=True)
