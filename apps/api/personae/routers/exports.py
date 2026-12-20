# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Export endpoints for simulation run results.

Supported formats:
  GET /runs/{run_id}/export/csv      — long-format CSV (one row per response)
  GET /runs/{run_id}/export/csv-wide — wide-format CSV (one row per persona,
                                       columns = Q1, Q2, … + demographic attrs)
                                       SPSS-ready: column labels included in header
  GET /runs/{run_id}/export/json     — full run snapshot as structured JSON

All exports include persona demographics, question text, and parsed values.
"""
import csv
import io
import json
from collections import defaultdict
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.session import get_session
from personae.db.models import (
    SimulationRun, Survey, Question, Persona, Response, ValidationReport
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _load_run_data(run_id: UUID, session: AsyncSession):
    """Load all data needed for any export format. Raises 404 if run not found."""
    run = await session.get(SimulationRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    survey = await session.get(Survey, run.survey_id)

    stmt_q = select(Question).where(Question.survey_id == run.survey_id).order_by(Question.order)
    questions = (await session.execute(stmt_q)).scalars().all()

    stmt_r = select(Response).where(Response.run_id == run_id)
    responses = (await session.execute(stmt_r)).scalars().all()

    # Collect unique persona IDs
    persona_ids = list({r.persona_id for r in responses})
    personas: dict[UUID, Persona] = {}
    for pid in persona_ids:
        p = await session.get(Persona, pid)
        if p:
            personas[pid] = p

    return run, survey, questions, responses, personas


def _parsed_val(response: Response) -> Any:
    if response.parsed_value:
        return response.parsed_value.get("value", "")
    return ""


# ---------------------------------------------------------------------------
# Long-format CSV
# ---------------------------------------------------------------------------

@router.get("/{run_id}/export/csv")
async def export_csv_long(run_id: str, session: AsyncSession = Depends(get_session)):
    """
    Long-format CSV: one row per (persona × question) response.
    Includes persona demographics, question text/type, and parsed answer.
    """
    run, survey, questions, responses, personas = await _load_run_data(UUID(run_id), session)

    # Build question lookup
    q_by_id: dict[UUID, Question] = {q.id: q for q in questions}

    # Collect all demographic attribute keys across all personas
    all_attr_keys: list[str] = sorted({
        k for p in personas.values() for k in (p.attributes or {})
    })

    fieldnames = (
        ["run_id", "persona_id", "question_id", "question_order", "question_type",
         "question_text", "answer", "parse_status", "token_count"]
        + [f"attr_{k}" for k in all_attr_keys]
    )

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for r in responses:
        q = q_by_id.get(r.question_id)
        p = personas.get(r.persona_id)
        attrs = (p.attributes or {}) if p else {}
        row = {
            "run_id": str(r.run_id),
            "persona_id": str(r.persona_id),
            "question_id": str(r.question_id),
            "question_order": q.order if q else "",
            "question_type": q.type if q else "",
            "question_text": q.text if q else "",
            "answer": str(_parsed_val(r)),
            "parse_status": r.parse_status,
            "token_count": r.token_count,
        }
        for k in all_attr_keys:
            row[f"attr_{k}"] = attrs.get(k, "")
        writer.writerow(row)

    output.seek(0)
    return StreamingResponse(
        output,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=run_{run_id}_long.csv"},
    )


# ---------------------------------------------------------------------------
# Wide-format CSV (SPSS-ready)
# ---------------------------------------------------------------------------

@router.get("/{run_id}/export/csv-wide")
async def export_csv_wide(run_id: str, session: AsyncSession = Depends(get_session)):
    """
    Wide-format CSV: one row per persona.
    Columns: persona_id, demographic attrs, Q1…Qn (short variable names).
    Row 2 contains full question text for use as SPSS variable labels.
    """
    run, survey, questions, responses, personas = await _load_run_data(UUID(run_id), session)

    # Build answer lookup: {persona_id: {question_id: parsed_value}}
    answers: dict[UUID, dict[UUID, Any]] = defaultdict(dict)
    for r in responses:
        answers[r.persona_id][r.question_id] = _parsed_val(r)

    all_attr_keys: list[str] = sorted({
        k for p in personas.values() for k in (p.attributes or {})
    })

    # Variable names: Q1, Q2, … using question order
    q_var_names = {q.id: f"Q{q.order + 1:02d}_{q.type[:4]}" for q in questions}

    fieldnames = ["persona_id"] + [f"attr_{k}" for k in all_attr_keys] + [
        q_var_names[q.id] for q in questions
    ]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    # Row 2: variable labels (question texts) — marks as SPSS label row
    label_row = {"persona_id": "__LABELS__"}
    for k in all_attr_keys:
        label_row[f"attr_{k}"] = k
    for q in questions:
        label_row[q_var_names[q.id]] = q.text[:100]  # SPSS label limit
    writer.writerow(label_row)

    for pid, persona in personas.items():
        attrs = persona.attributes or {}
        row = {"persona_id": str(pid)}
        for k in all_attr_keys:
            row[f"attr_{k}"] = attrs.get(k, "")
        for q in questions:
            row[q_var_names[q.id]] = str(answers[pid].get(q.id, ""))
        writer.writerow(row)

    output.seek(0)
    return StreamingResponse(
        output,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=run_{run_id}_wide.csv"},
    )


# ---------------------------------------------------------------------------
# JSON export — full structured snapshot
# ---------------------------------------------------------------------------

@router.get("/{run_id}/export/json")
async def export_json(run_id: str, session: AsyncSession = Depends(get_session)):
    """
    Full structured JSON export of a run.
    Includes run metadata, survey, personas, and all responses keyed by persona.
    """
    run, survey, questions, responses, personas = await _load_run_data(UUID(run_id), session)

    # Validation report (optional)
    stmt_v = select(ValidationReport).where(ValidationReport.run_id == UUID(run_id))
    val_report = (await session.execute(stmt_v)).scalars().first()

    # Build persona → answers structure
    answers_by_persona: dict[str, list] = defaultdict(list)
    q_by_id: dict[UUID, Question] = {q.id: q for q in questions}
    for r in responses:
        q = q_by_id.get(r.question_id)
        answers_by_persona[str(r.persona_id)].append({
            "question_id": str(r.question_id),
            "question_order": q.order if q else None,
            "question_text": q.text if q else None,
            "question_type": q.type if q else None,
            "answer": _parsed_val(r),
            "parse_status": r.parse_status,
            "token_count": r.token_count,
        })

    payload = {
        "export_format": "personae_run_v1",
        "run": {
            "id": str(run.id),
            "status": run.status,
            "input_mode": run.input_mode,
            "llm_config": run.llm_config,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            "progress": run.progress,
        },
        "survey": {
            "id": str(survey.id) if survey else None,
            "title": survey.title if survey else None,
            "description": survey.description if survey else None,
            "questions": [
                {
                    "id": str(q.id),
                    "order": q.order,
                    "type": q.type,
                    "text": q.text,
                    "options": q.options,
                    "scale": q.scale,
                    "required": q.required,
                }
                for q in questions
            ],
        },
        "personas": [
            {
                "id": str(pid),
                "attributes": p.attributes,
                "enrichment_text": p.enrichment_text,
                "seed": p.seed,
                "responses": sorted(
                    answers_by_persona.get(str(pid), []),
                    key=lambda x: x.get("question_order") or 0,
                ),
            }
            for pid, p in personas.items()
        ],
        "validation": {
            "coverage_score": val_report.coverage_score if val_report else None,
            "parse_failure_rate": val_report.parse_failure_rate if val_report else None,
            "inter_agent_variance": val_report.inter_agent_variance if val_report else None,
            "calibration_score": val_report.calibration_score if val_report else None,
            "reliability_flag": val_report.reliability_flag if val_report else None,
            "grounding_provenance": val_report.grounding_provenance if val_report else None,
        } if val_report else None,
    }

    json_bytes = json.dumps(payload, indent=2, default=str).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(json_bytes),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=run_{run_id}.json"},
    )


# ---------------------------------------------------------------------------
# Legacy stub redirects
# ---------------------------------------------------------------------------

@router.get("/{run_id}/artefact")
async def get_artefact(run_id: str):
    """Deprecated — use /export/json instead."""
    raise HTTPException(
        status_code=301,
        detail=f"Use /runs/{run_id}/export/json",
        headers={"Location": f"/runs/{run_id}/export/json"},
    )


@router.post("/{run_id}/replay", status_code=501)
async def replay_run(run_id: str):
    raise HTTPException(status_code=501, detail="Run replay not yet implemented.")
