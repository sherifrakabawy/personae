# SPDX-License-Identifier: AGPL-3.0-or-later
"""
DistrictRegistry — loads and provides lookup for all district profiles.

Usage:
    registry = DistrictRegistry.load()
    district = registry.get("cairo_zamalek")
    district = registry.get_by_code("01-01")
    districts = registry.for_cluster("greater_cairo")

    # For IPF sampling — returns (district_code, weight) pairs
    weights = registry.population_weights()
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .schema import DistrictProfile

log = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent.parent / "data" / "districts"


class DistrictRegistry:
    """In-memory registry of all district profiles."""

    def __init__(self, profiles: list[DistrictProfile]):
        self._by_code: dict[str, DistrictProfile] = {p.code: p for p in profiles}
        self._by_slug: dict[str, DistrictProfile] = {
            _slugify(p.name_en): p for p in profiles
        }
        self._profiles = profiles

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DistrictRegistry":
        """Load from JSON file. Falls back to built-in seed data if not found."""
        from .loader import load_egypt_districts
        profiles = load_egypt_districts(path)
        log.info("DistrictRegistry loaded %d districts", len(profiles))
        return cls(profiles)

    def get(self, name_slug: str) -> Optional[DistrictProfile]:
        return self._by_slug.get(name_slug)

    def get_by_code(self, code: str) -> Optional[DistrictProfile]:
        return self._by_code.get(code)

    def for_cluster(self, cluster: str) -> list[DistrictProfile]:
        return [p for p in self._profiles if p.cluster == cluster]

    def all(self) -> list[DistrictProfile]:
        return list(self._profiles)

    def population_weights(self) -> list[tuple[str, float]]:
        """
        Returns (district_code, normalized_weight) pairs for IPF sampling.
        Weight = district adult population / total adult population.
        """
        totals = []
        for p in self._profiles:
            pop = p.population_adult_18plus.value
            if pop is not None:
                totals.append((p.code, float(pop)))

        grand_total = sum(t for _, t in totals)
        if grand_total == 0:
            # Fallback: uniform weights
            n = len(self._profiles)
            return [(p.code, 1.0 / n) for p in self._profiles]

        return [(code, pop / grand_total) for code, pop in totals]

    def coverage_report(self) -> dict:
        """Summary of data coverage across all districts."""
        from collections import Counter
        from .schema import Reliability

        all_fields_reliability: Counter = Counter()
        per_district = {}

        for p in self._profiles:
            score = p.coverage_score()
            per_district[p.name_en] = round(score, 3)
            for fname, fval in p.__dict__.items():
                if hasattr(fval, "reliability"):
                    all_fields_reliability[fval.reliability.value] += 1

        total = sum(all_fields_reliability.values())
        return {
            "total_districts": len(self._profiles),
            "avg_coverage_score": round(
                sum(per_district.values()) / max(len(per_district), 1), 3
            ),
            "reliability_breakdown": {
                k: round(v / total, 3) for k, v in all_fields_reliability.items()
            },
            "lowest_coverage_districts": sorted(
                per_district.items(), key=lambda x: x[1]
            )[:10],
            "flagged_fields_needing_review": sum(
                1 for p in self._profiles
                for _, f in p.flagged_fields()
                if hasattr(f, "reliability") and f.reliability.value in ("flagged", "llm_sourced")
            ),
        }


def _slugify(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
