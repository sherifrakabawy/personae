# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validation metric calculations."""
from typing import Sequence


def parse_failure_rate(responses: Sequence) -> float:
    if not responses:
        return 0.0
    failed = sum(1 for r in responses if getattr(r, "parse_status", "ok") == "failed")
    return failed / len(responses)


def inter_agent_variance(responses: Sequence) -> float:
    """
    Rough proxy: proportion of unique parsed values across numeric responses.
    Returns 0.0 if no numeric responses found.
    """
    numeric_vals: list[float] = []
    for r in responses:
        pv = getattr(r, "parsed_value", None)
        if pv and isinstance(pv.get("value"), (int, float)):
            numeric_vals.append(float(pv["value"]))
    if len(numeric_vals) < 2:
        return 0.0
    import statistics
    try:
        mean = statistics.mean(numeric_vals)
        stdev = statistics.stdev(numeric_vals)
        return stdev / mean if mean else 0.0
    except Exception:
        return 0.0
