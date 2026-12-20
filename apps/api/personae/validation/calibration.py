# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Calibration: compares synthetic response distributions to RDR reference data.

For each question in a run, we:
1. Look up the best-matching RDR entry by topic + type + country
2. Compute a divergence score between synthetic output and reference distribution
3. Return a calibration summary

Divergence metric:
- Categorical (MC/checkbox): Jensen-Shannon divergence (0=identical, 1=maximally different)
- Numeric (Likert/rating/NPS): normalised |Δmean| / reference_std_dev

Calibration score (0–100): 100 − mean_divergence × 100
A score of 100 = perfect match to reference. A score of 0 = maximum divergence.
Scores are informational, not pass/fail thresholds.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Divergence functions
# ---------------------------------------------------------------------------

def _js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    """Jensen-Shannon divergence between two categorical distributions (0–1)."""
    all_keys = set(p) | set(q)
    p_vals = [p.get(k, 0.0) for k in all_keys]
    q_vals = [q.get(k, 0.0) for k in all_keys]

    # Normalise
    p_sum = sum(p_vals) or 1.0
    q_sum = sum(q_vals) or 1.0
    p_norm = [v / p_sum for v in p_vals]
    q_norm = [v / q_sum for v in q_vals]

    m = [(pi + qi) / 2 for pi, qi in zip(p_norm, q_norm)]

    def _kl(a, b):
        return sum(
            ai * math.log(ai / bi)
            for ai, bi in zip(a, b)
            if ai > 0 and bi > 0
        )

    return (_kl(p_norm, m) + _kl(q_norm, m)) / 2


def _numeric_divergence(
    synthetic_mean: float,
    ref_mean: float,
    ref_std: Optional[float],
    scale_max: float = 10.0,
) -> float:
    """Normalised absolute difference between means, clipped to [0, 1]."""
    if ref_std and ref_std > 0:
        return min(abs(synthetic_mean - ref_mean) / ref_std, 1.0)
    # Fall back to range-normalised divergence
    return min(abs(synthetic_mean - ref_mean) / scale_max, 1.0)


# ---------------------------------------------------------------------------
# Per-question calibration
# ---------------------------------------------------------------------------

def calibrate_question(
    question_type: str,
    question_topic: str,
    synthetic_responses: list,   # list of parsed values (str or numeric)
    country_iso: Optional[str] = None,
) -> Optional[dict]:
    """
    Calibrate a single question's synthetic responses against RDR reference data.

    Returns a dict with keys:
    - rdr_source: str
    - divergence: float (0–1)
    - calibration_score: float (0–100)
    - synthetic_distribution: dict
    - reference_distribution: dict
    - n_synthetic: int
    - n_reference: int
    - notes: str | None

    Returns None if no matching RDR entry is found.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[4]))
    from packages.rdr.repository import RDRRepository

    repo = RDRRepository()
    entry = repo.get_calibration_target(
        question_topic=question_topic,
        question_type=question_type,
        country_iso=country_iso,
    )
    if not entry:
        return None

    dist = entry.distribution
    n = len(synthetic_responses)
    if n == 0:
        return None

    numeric_types = {"likert", "rating", "nps"}

    if question_type in numeric_types:
        # Numeric comparison
        try:
            numeric_vals = [float(r) for r in synthetic_responses if r is not None]
        except (TypeError, ValueError):
            return None
        if not numeric_vals:
            return None

        synth_mean = sum(numeric_vals) / len(numeric_vals)
        ref_mean = dist.mean
        ref_std = dist.std_dev

        if ref_mean is None:
            return None

        scale_max = 10.0 if question_type == "nps" else 5.0
        divergence = _numeric_divergence(synth_mean, ref_mean, ref_std, scale_max)
        return {
            "rdr_source": f"{entry.source_name} ({entry.source_year})",
            "divergence": round(divergence, 4),
            "calibration_score": round((1 - divergence) * 100, 1),
            "synthetic_distribution": {"mean": round(synth_mean, 3), "n": n},
            "reference_distribution": {
                "mean": ref_mean,
                "std_dev": ref_std,
                "n": dist.n_respondents,
            },
            "n_synthetic": n,
            "n_reference": dist.n_respondents,
            "notes": entry.applicability_notes,
        }

    elif dist.proportions:
        # Categorical comparison
        # Build synthetic proportions
        from collections import Counter
        counts = Counter(str(r) for r in synthetic_responses if r is not None)
        total = sum(counts.values()) or 1
        synth_props = {k: v / total for k, v in counts.items()}

        divergence = _js_divergence(synth_props, dist.proportions)
        return {
            "rdr_source": f"{entry.source_name} ({entry.source_year})",
            "divergence": round(divergence, 4),
            "calibration_score": round((1 - divergence) * 100, 1),
            "synthetic_distribution": synth_props,
            "reference_distribution": dist.proportions,
            "n_synthetic": n,
            "n_reference": dist.n_respondents,
            "notes": entry.applicability_notes,
        }

    return None


# ---------------------------------------------------------------------------
# Run-level calibration summary
# ---------------------------------------------------------------------------

def calibrate_run(
    questions: list[dict],  # [{id, type, text, topic}, ...]
    responses_by_question: dict[str, list],  # {question_id: [parsed_values]}
    country_iso: Optional[str] = None,
) -> dict:
    """
    Run calibration across all questions that have RDR matches.

    Returns:
    {
        "overall_calibration_score": float | None,
        "questions_calibrated": int,
        "questions_total": int,
        "details": {question_id: calibration_result_dict}
    }
    """
    details = {}
    scores = []

    for q in questions:
        qid = str(q.get("id", ""))
        qtype = q.get("type", "")
        # Derive topic from question text if not explicit
        topic = q.get("topic") or _infer_topic(q.get("text", ""))
        values = responses_by_question.get(qid, [])

        result = calibrate_question(
            question_type=qtype,
            question_topic=topic,
            synthetic_responses=values,
            country_iso=country_iso,
        )
        if result:
            details[qid] = result
            scores.append(result["calibration_score"])

    return {
        "overall_calibration_score": round(sum(scores) / len(scores), 1) if scores else None,
        "questions_calibrated": len(scores),
        "questions_total": len(questions),
        "details": details,
    }


def _infer_topic(question_text: str) -> str:
    """Best-effort topic extraction from question text for RDR matching."""
    text = question_text.lower().strip()
    # Strip common preambles
    for prefix in ("how much do you ", "do you ", "how ", "what is ", "please rate "):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    # Take first 8 words as topic
    return " ".join(text.split()[:8]).rstrip("?.")
