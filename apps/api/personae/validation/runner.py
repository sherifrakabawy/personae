# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""ValidationRunner: computes and persists a ValidationReport for a completed run."""
import logging
import uuid
from collections import defaultdict

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.models import Response, Question, SimulationRun, ValidationReport
from personae.grounding.coverage import CoverageScorer
from personae.validation.metrics import parse_failure_rate, inter_agent_variance
from personae.validation.calibration import calibrate_run

logger = logging.getLogger(__name__)


class ValidationRunner:
    async def run(self, run_id: uuid.UUID, session: AsyncSession) -> ValidationReport:
        logger.info("ValidationRunner: computing metrics for run %s", run_id)

        run = await session.get(SimulationRun, run_id)
        cohort = await session.get(
            __import__("personae.db.models", fromlist=["Cohort"]).Cohort, run.cohort_id
        )

        stmt = select(Response).where(Response.run_id == run_id)
        responses = (await session.execute(stmt)).scalars().all()

        # Load questions for calibration
        stmt_q = select(Question).where(Question.survey_id == run.survey_id)
        questions = (await session.execute(stmt_q)).scalars().all()

        coverage_scorer = CoverageScorer()
        coverage = coverage_scorer.score(cohort.country_context or "")

        pfr = parse_failure_rate(responses)
        variance = inter_agent_variance(responses)

        # --- RDR Calibration ---
        country_iso = cohort.country_context or None
        responses_by_question: dict[str, list] = defaultdict(list)
        for r in responses:
            if r.parsed_value:
                val = r.parsed_value.get("value")
                responses_by_question[str(r.question_id)].append(val)

        questions_for_cal = [
            {
                "id": str(q.id),
                "type": q.type,
                "text": q.text,
                "options": q.options or [],
                "scale": q.scale or {},
            }
            for q in questions
        ]

        # Fill any RDR gaps with LLM-generated estimates before calibrating
        try:
            import sys
            from pathlib import Path as _Path
            sys.path.insert(0, str(_Path(__file__).parents[4]))
            from packages.rdr.generator import ensure_rdr_coverage
            await ensure_rdr_coverage(
                questions=questions_for_cal,
                country_iso=country_iso or "",
                llm_config=run.llm_config,
            )
        except Exception as _gen_exc:
            logger.warning("RDR generator prefill failed (non-fatal): %s", _gen_exc)

        calibration_result = calibrate_run(
            questions=questions_for_cal,
            responses_by_question=dict(responses_by_question),
            country_iso=country_iso,
        )
        calibration_score = calibration_result.get("overall_calibration_score")

        # Reliability flag incorporates calibration when available
        if pfr < 0.05 and variance > 0.1:
            if calibration_score is None or calibration_score >= 60:
                reliability = "high"
            else:
                reliability = "moderate"
        elif pfr < 0.15:
            reliability = "moderate"
        else:
            reliability = "low"

        report = ValidationReport(
            run_id=run_id,
            coverage_score=coverage,
            parse_failure_rate=pfr,
            inter_agent_variance=variance,
            calibration_score=calibration_score,
            reliability_flag=reliability,
            grounding_provenance={
                "input_mode": run.input_mode,
                "coverage_label": coverage_scorer.label(coverage),
                "calibration": calibration_result,
            },
        )
        session.add(report)
        await session.commit()
        await session.refresh(report)
        logger.info(
            "ValidationRunner: run %s — coverage=%.0f pfr=%.3f calibration=%s reliability=%s",
            run_id, coverage, pfr,
            f"{calibration_score:.1f}" if calibration_score is not None else "n/a",
            reliability,
        )
        return report
