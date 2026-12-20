# SPDX-License-Identifier: AGPL-3.0-or-later
"""CoverageScorer: estimates LLM training data coverage for a given population."""

_HIGH_COVERAGE = {"US", "GB", "CA", "AU", "DE", "FR", "JP", "KR", "NL", "SE", "NO", "DK"}
_MEDIUM_COVERAGE = {
    "BR", "MX", "AR", "CL", "CO", "PL", "CZ", "HU", "RO", "ZA", "EG", "TR", "RU", "CN", "IN",
}


class CoverageScorer:
    def score(self, country_context: str) -> float:
        code = (country_context or "").upper()
        if code in _HIGH_COVERAGE:
            return 82.0
        if code in _MEDIUM_COVERAGE:
            return 55.0
        return 35.0

    def label(self, score: float) -> str:
        if score >= 70:
            return "high"
        if score >= 40:
            return "medium"
        return "low"
