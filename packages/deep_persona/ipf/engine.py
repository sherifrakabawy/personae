# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Iterative Proportional Fitting (IPF) engine for persona generation.

Generates N demographic vectors where every marginal distribution
matches the target within tolerance, and hard constraints on known
joint distributions are respected.

Algorithm:
  1. Sample N vectors independently per dimension (ignores correlations)
  2. Apply hard constraints: for each vector, re-sample constrained
     dimensions based on active constraints for that vector's context
  3. IPF correction pass: adjust weights so marginals match targets
  4. Assign population weights to each vector

Usage:
    from packages.deep_persona.ipf import IPFEngine, EgyptDistributions

    engine = IPFEngine(EgyptDistributions.all(), seed=42)
    vectors = engine.generate(n=10_000)
    # Each vector: dict of dimension_name -> category_label + "weight" key
"""
from __future__ import annotations

import random
import logging
from collections import Counter
from typing import Optional

from .distributions import DimensionSpec, EgyptDistributions
from .constraints import EGYPT_CONSTRAINTS, get_active_constraints

log = logging.getLogger(__name__)

# Dimension assignment order matters — earlier dimensions are available
# as context when constrained dimensions are sampled.
_ASSIGNMENT_ORDER = [
    "age",
    "gender",
    "governorate_cluster",
    "religion",   # religion before residence so Christian→urban constraint fires
    "residence",
    "education",
    "wealth_tier",
    "employment",
    "marital_status",
    "religiosity",
    "political_orientation",
    "trust_in_army",
    "institutional_trust_level",
    "media_primary_platform",
    "echo_chamber_score",
    "football_club",
    "football_emotional_investment",
    "music_generation",
]


class IPFEngine:
    """
    Generates calibrated demographic vectors for persona sampling.

    Args:
        dimensions:   list of DimensionSpec (use EgyptDistributions.all())
        constraints:  list of HardConstraint (default: EGYPT_CONSTRAINTS)
        seed:         random seed for reproducibility
        tolerance:    max allowed deviation from target marginal (default 0.005 = 0.5%)
    """

    def __init__(
        self,
        dimensions: list[DimensionSpec],
        constraints=None,
        seed: int = 42,
        tolerance: float = 0.008,
    ):
        self.dims: dict[str, DimensionSpec] = {d.name: d for d in dimensions}
        self.constraints = constraints if constraints is not None else EGYPT_CONSTRAINTS
        self.seed = seed
        self.tolerance = tolerance
        self._rng = random.Random(seed)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, n: int) -> list[dict]:
        """
        Generate n calibrated demographic vectors.

        Returns list of dicts, each containing:
          - one key per dimension with the sampled category label
          - "weight": float — population weight for aggregation
          - "persona_index": int
        """
        log.info("IPFEngine: generating %d vectors (seed=%d)", n, self.seed)

        vectors = self._sample_with_constraints(n)
        # More iterations and relaxed tolerance for small samples
        effective_tolerance = max(self.tolerance, 1.5 / n)  # at n=100: 0.015 (1.5%)
        old_tol = self.tolerance
        self.tolerance = effective_tolerance
        vectors = self._ipf_correct(vectors, max_iterations=200)
        self.tolerance = old_tol
        vectors = self._assign_weights(vectors)

        log.info("IPFEngine: done. Calibration report:")
        self._log_calibration_report(vectors)

        return vectors

    def validate(self, vectors: list[dict]) -> dict[str, dict]:
        """
        Validate marginals of generated vectors against targets.

        Returns dict of dimension_name -> {
            "max_deviation": float,
            "passed": bool,
            "details": {category: {target, actual, deviation}}
        }
        """
        results = {}
        n = len(vectors)

        for dim_name, dim in self.dims.items():
            counts = Counter(v[dim_name] for v in vectors if dim_name in v)
            details = {}
            max_dev = 0.0

            for cat, target_w in zip(dim.categories, dim.weights):
                actual = counts.get(cat, 0) / n
                deviation = abs(actual - target_w)
                max_dev = max(max_dev, deviation)
                details[cat] = {
                    "target": round(target_w, 4),
                    "actual": round(actual, 4),
                    "deviation": round(deviation, 4),
                }

            results[dim_name] = {
                "max_deviation": round(max_dev, 4),
                "passed": max_dev <= self.tolerance,
                "confidence": dim.confidence,
                "details": details,
            }

        return results

    # ── Private methods ───────────────────────────────────────────────────────

    def _sample_with_constraints(self, n: int) -> list[dict]:
        """
        Sample n vectors dimension-by-dimension in assignment order.
        For each dimension, check if any hard constraints are active
        given the already-assigned dimensions, and sample accordingly.
        """
        vectors = []

        # Build ordered list of dims to assign
        ordered_dims = []
        for name in _ASSIGNMENT_ORDER:
            if name in self.dims:
                ordered_dims.append(self.dims[name])
        # Append any dims not in the assignment order
        for dim in self.dims.values():
            if dim.name not in _ASSIGNMENT_ORDER:
                ordered_dims.append(dim)

        for i in range(n):
            vector: dict = {"persona_index": i}

            for dim in ordered_dims:
                active = get_active_constraints(vector, dim.name)

                if active:
                    # Use the last (most specific) active constraint's adjustment
                    # TODO: in future, blend multiple active constraints
                    adjustment = active[-1].get_adjustment(vector)
                    cats = list(adjustment.keys())
                    weights = list(adjustment.values())
                else:
                    cats = dim.categories
                    weights = dim.weights

                vector[dim.name] = self._rng.choices(cats, weights=weights, k=1)[0]

            vectors.append(vector)

        return vectors

    def _ipf_correct(self, vectors: list[dict], max_iterations: int = 50) -> list[dict]:
        """
        Soft IPF correction: iteratively re-sample cells that deviate
        from target marginals beyond tolerance.

        This is a simplified IPF that works on a sample (not a table),
        using targeted resampling rather than cell rescaling.
        """
        n = len(vectors)

        for iteration in range(max_iterations):
            any_violation = False

            for dim_name, dim in self.dims.items():
                counts = Counter(v[dim_name] for v in vectors if dim_name in v)
                actuals = {cat: counts.get(cat, 0) / n for cat in dim.categories}

                for cat, target_w in zip(dim.categories, dim.weights):
                    actual = actuals[cat]
                    deviation = actual - target_w

                    if abs(deviation) <= self.tolerance:
                        continue

                    any_violation = True

                    if deviation > 0:
                        # Over-represented: convert some to under-represented categories
                        under_cats = [
                            c for c, tw in zip(dim.categories, dim.weights)
                            if actuals[c] < tw - self.tolerance
                        ]
                        if not under_cats:
                            continue

                        n_to_fix = max(1, int(abs(deviation) * n * 0.5))

                        # Find vectors with over-represented category to resample
                        candidates = [v for v in vectors if v[dim_name] == cat]
                        self._rng.shuffle(candidates)

                        for vec in candidates[:n_to_fix]:
                            under_weights = [
                                dim.weights[dim.categories.index(c)] for c in under_cats
                            ]
                            new_cat = self._rng.choices(under_cats, weights=under_weights, k=1)[0]
                            # Resample constrained dimensions that depend on this one
                            vec[dim_name] = new_cat
                            self._propagate_constraints(vec, changed_dim=dim_name)

            if not any_violation:
                log.debug("IPF converged at iteration %d", iteration + 1)
                break
        else:
            log.warning("IPF did not fully converge after %d iterations", max_iterations)

        return vectors

    def _propagate_constraints(self, vector: dict, changed_dim: str):
        """
        After changing a dimension value, re-sample any downstream
        dimensions that have hard constraints depending on changed_dim.
        """
        # Find dimensions that have active constraints based on changed_dim
        changed_idx = _ASSIGNMENT_ORDER.index(changed_dim) if changed_dim in _ASSIGNMENT_ORDER else -1
        if changed_idx < 0:
            return

        for dim_name in _ASSIGNMENT_ORDER[changed_idx + 1:]:
            if dim_name not in self.dims:
                continue
            dim = self.dims[dim_name]
            active = get_active_constraints(vector, dim_name)
            if active:
                adjustment = active[-1].get_adjustment(vector)
                cats = list(adjustment.keys())
                weights = list(adjustment.values())
                vector[dim_name] = self._rng.choices(cats, weights=weights, k=1)[0]

    def _assign_weights(self, vectors: list[dict]) -> list[dict]:
        """
        Assign each vector a population weight representing the fraction
        of the real population it stands for.

        Simple approach: 1/n (uniform, since IPF has already calibrated
        the distribution). In future: compute exact cell weights from
        census microdata.
        """
        n = len(vectors)
        for v in vectors:
            v["weight"] = 1.0 / n
        return vectors

    def _log_calibration_report(self, vectors: list[dict]):
        report = self.validate(vectors)
        for dim_name, result in report.items():
            status = "✓" if result["passed"] else "✗"
            conf = result["confidence"]
            log.info(
                "  %s %s (confidence=%s, max_deviation=%.4f)",
                status, dim_name, conf, result["max_deviation"],
            )
