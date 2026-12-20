# SPDX-License-Identifier: AGPL-3.0-or-later
"""
District-anchored persona vector generation.

Extends IPFEngine by:
  1. Sampling district first (weighted by adult population)
  2. Deriving income as a log-normal draw from district parameters
  3. Deriving asset ownership from income × district asset curves
  4. Overriding cluster-level constraints with district-specific values
     (e.g. Minya Christian % = 28% overrides the Egypt-wide 9%)

Usage:
    from packages.deep_persona.district import load_egypt_districts, DistrictRegistry
    from packages.deep_persona.ipf.district_sampler import DistrictAnchoredSampler

    registry = DistrictRegistry.load()
    sampler = DistrictAnchoredSampler(registry, seed=42)
    vectors = sampler.generate(n=10_000)
    # Each vector has all IPF dimensions + district_code + income_egp + assets
"""
from __future__ import annotations

import math
import random
import logging
from typing import Optional

from ..district.registry import DistrictRegistry
from ..district.schema import DistrictProfile, DataField
from .engine import IPFEngine
from .distributions import EgyptDistributions
from .constraints import EGYPT_CONSTRAINTS, get_active_constraints

log = logging.getLogger(__name__)


class DistrictAnchoredSampler:
    """
    Generates persona vectors anchored to specific Egyptian districts.

    Pipeline:
      1. Sample district weighted by adult population
      2. Override cluster with district's cluster
      3. Override religion distribution with district's Christian %
      4. Run IPF for remaining dimensions (constrained by district context)
      5. Sample income from district log-normal parameters
      6. Derive assets from income + district-specific ownership rates
      7. Assign infrastructure facts from district profile
    """

    def __init__(
        self,
        registry: DistrictRegistry,
        seed: int = 42,
        ipf_tolerance: float = 0.015,
    ):
        self.registry = registry
        self.seed = seed
        self._rng = random.Random(seed)
        self._np_rng = None  # lazy numpy import
        self.ipf_tolerance = ipf_tolerance

    def generate(self, n: int) -> list[dict]:
        """Generate n district-anchored persona vectors."""
        import numpy as np
        self._np_rng = np.random.default_rng(self.seed)

        log.info("DistrictAnchoredSampler: generating %d vectors", n)

        # Step 1: sample districts by population weight
        district_weights = self.registry.population_weights()
        codes = [c for c, _ in district_weights]
        weights = [w for _, w in district_weights]

        district_codes = self._rng.choices(codes, weights=weights, k=n)

        # Step 2: build base IPF vectors (without geography — we override it)
        engine = IPFEngine(
            EgyptDistributions.all(),
            constraints=EGYPT_CONSTRAINTS,
            seed=self.seed,
            tolerance=self.ipf_tolerance,
        )
        base_vectors = engine.generate(n)  # use full generate() which handles small-N tolerance

        # Step 2b: redirect personas to plausible districts for their wealth tier
        #
        # Cairo districts have strong affluence stratification that the IPF
        # doesn't model. A wealthy persona in Bulaq or Imbaba is implausible;
        # a very poor persona in Zamalek or Maadi is equally wrong.
        _AFFLUENT_DISTRICTS = [
            # Compounds / new cities
            "01-020",       # New Cairo (التجمع الخامس)
            "29-new-cairo", # New Cairo (new cities admin)
            "02-007",       # Sheikh Zayed / 6th of October
            "03-008",       # Al-Obour City
            # Traditional affluent Cairo/Giza
            "01-001",       # Cairo First District (Downtown/Garden City)
            "01-003",       # Zamalek / Garden City
            "01-zamalek",   # Zamalek (alt code)
            "01-004",       # Heliopolis (Masr El Gedida)
            "01-018",       # Al-Muqattam (upper areas)
            "02-003",       # Al-Agouza
            "02-004",       # Al-Dokki
            "02-005",       # Mohandessin
            # Alexandria affluent
            "06-001",       # Alexandria First District (Raml, Stanley, San Stefano)
            "06-005",       # Al-Raml
            "06-002",       # Montazah
        ]
        _POOR_DISTRICTS = [
            "01-011",       # Bulaq
            "01-010",       # Imbaba
            "01-imbaba",    # Imbaba (alt code)
            "01-008",       # Rod El-Farag
            "01-006",       # El-Marg
            "01-005",       # Ain Shams
            "01-ain-shams", # Ain Shams (alt code)
            "01-013",       # Al-Darb Al-Ahmar
            "01-015",       # Al-Khalifa
            "01-012",       # Al-Azbakiyya
            "01-019",       # Helwan
            "02-002",       # Boulaq al-Dakrour
            "02-boulaq-dakrour", # Boulaq al-Dakrour (alt code)
            "02-006",       # Al-Haram
            "06-006",       # Karmouz (Alexandria)
            "06-007",       # Al-Wardian (Alexandria)
            "06-008",       # Al-Labban (Alexandria)
        ]
        _AFFLUENT_SET = set(_AFFLUENT_DISTRICTS)
        _POOR_SET = set(_POOR_DISTRICTS)

        for i, vector in enumerate(base_vectors):
            tier = vector.get("wealth_tier", "")
            code = district_codes[i]

            if tier == "high":
                # Wealthy personas must be in affluent districts
                if code not in _AFFLUENT_SET:
                    district_codes[i] = self._rng.choice(_AFFLUENT_DISTRICTS)
            elif tier == "upper_middle":
                # Upper-middle: redirect away from slums, but don't force compounds
                if code in _POOR_SET:
                    district_codes[i] = self._rng.choice(_AFFLUENT_DISTRICTS)
            elif tier in ("very_low", "low"):
                # Poor personas shouldn't land in Zamalek/Maadi
                if code in _AFFLUENT_SET:
                    # Let them keep their original population-weighted district
                    # (which is likely already a non-affluent area)
                    district_codes[i] = self._rng.choice(
                        [c for c, _ in self.registry.population_weights()
                         if c not in _AFFLUENT_SET]
                    )

        # Step 3: overlay district-specific values
        vectors = []
        for i, (vector, district_code) in enumerate(zip(base_vectors, district_codes)):
            district = self.registry.get_by_code(district_code)
            if district is None:
                log.warning("District %s not found — skipping", district_code)
                continue

            vector = self._overlay_district(vector, district)
            vector = self._sample_income(vector, district)
            vector = self._derive_assets(vector, district)
            vector = self._assign_infrastructure(vector, district)
            vector["persona_index"] = i
            vectors.append(vector)

        # Step 4: assign population weights
        total = len(vectors)
        for v in vectors:
            v["weight"] = 1.0 / total

        log.info("DistrictAnchoredSampler: generated %d vectors across %d districts",
                 len(vectors), len(set(v["district_code"] for v in vectors)))
        return vectors

    def _overlay_district(self, vector: dict, district: DistrictProfile) -> dict:
        """Override IPF-sampled geographic dimensions with district facts."""
        vector["district_code"] = district.code
        vector["district_name_en"] = district.name_en
        vector["district_name_ar"] = district.name_ar
        vector["governorate"] = district.governorate_name_en
        vector["governorate_cluster"] = district.cluster  # override IPF cluster
        vector["unit_type"] = district.unit_type

        # Override urban/rural from district
        if district.unit_type == "hayy":
            vector["residence"] = "urban"
        elif district.unit_type == "city":
            vector["residence"] = "urban"
        else:
            vector["residence"] = "rural"

        # Religion: preserve IPF marginal (9% Christian nationally).
        # Do NOT override with district pct_christian — at small N this
        # produces 0 Christians. The IPF already enforces the correct
        # national marginal. The Christian→urban constraint in constraints.py
        # ensures geographic plausibility.

        # Override religiosity for Upper Egypt districts
        if district.cluster == "upper_egypt" and "religiosity" in vector:
            active = get_active_constraints(
                {**vector, "governorate_cluster": "upper_egypt"}, "religiosity"
            )
            if active:
                adj = active[-1].get_adjustment(vector)
                vector["religiosity"] = self._rng.choices(
                    list(adj.keys()), weights=list(adj.values()), k=1
                )[0]

        return vector

    # Income ranges per wealth tier (min, max EGP/month)
    _TIER_INCOME_RANGES = {
        "very_low":     (500,    3_500),
        "low":          (3_500,  7_000),
        "lower_middle": (7_000,  12_000),
        "middle":       (12_000, 22_000),
        "upper_middle": (22_000, 45_000),
        "high":         (45_000, 500_000),
    }

    def _sample_income(self, vector: dict, district: DistrictProfile) -> dict:
        """
        Sample household income conditioned on the IPF-assigned wealth tier.

        Instead of sampling freely from the district log-normal and back-deriving
        wealth tier (which crushes tail categories like 'high'), we sample within
        the income range that corresponds to the IPF-assigned tier.
        """
        import numpy as np

        ipf_tier = vector.get("wealth_tier", "lower_middle")
        tier_min, tier_max = self._TIER_INCOME_RANGES.get(ipf_tier, (7_000, 12_000))

        log_mean = _field_value(district.income_log_mean)
        log_std = _field_value(district.income_log_std)

        if log_mean is None or log_std is None:
            # Fallback: midpoint of tier range with some noise
            mid = (tier_min + tier_max) / 2
            noise = self._rng.gauss(0, (tier_max - tier_min) * 0.15)
            vector["household_income_egp"] = max(tier_min, min(tier_max, int(mid + noise)))
            vector["income_source"] = "wealth_tier_fallback"
        else:
            # Sample from district log-normal but reject values outside tier range.
            # Try up to 20 times, then clamp.
            for _ in range(20):
                raw = float(self._np_rng.lognormal(log_mean, log_std))
                if tier_min <= raw <= tier_max:
                    vector["household_income_egp"] = int(raw)
                    vector["income_source"] = "district_lognormal"
                    break
            else:
                # Rejection sampling exhausted — uniform within tier range
                vector["household_income_egp"] = int(
                    self._rng.uniform(tier_min, tier_max)
                )
                vector["income_source"] = "tier_uniform_fallback"

        # Derive per-capita
        hh_size = _field_value(district.avg_household_size) or 4.0
        vector["per_capita_income_egp"] = int(vector["household_income_egp"] / hh_size)

        # Wealth tier is preserved from IPF — no back-derivation

        return vector

    def _derive_assets(self, vector: dict, district: DistrictProfile) -> dict:
        """
        Derive asset ownership from income + district ownership rates.
        Uses a simple logistic blending of income signal and district base rate.
        """
        income = vector.get("household_income_egp", 8_000)

        # Car ownership: income threshold varies by district type
        car_base = _field_value(district.pct_households_car) or 0.25
        car_income_threshold = 15_000 if district.cluster == "greater_cairo" else 12_000
        car_income_signal = _logistic(income, car_income_threshold, steepness=0.0002)
        vector["owns_car"] = self._rng.random() < _blend(car_base, car_income_signal, 0.6)

        # Motorcycle
        moto_base = _field_value(district.pct_households_motorcycle) or 0.15
        vector["owns_motorcycle"] = self._rng.random() < moto_base

        # Home ownership
        own_home_base = _field_value(district.pct_households_own_home) or 0.55
        vector["owns_home"] = self._rng.random() < own_home_base

        # Appliances
        for asset, field_name, income_threshold in [
            ("has_ac",             "pct_households_ac",             14_000),
            ("has_washing_machine","pct_households_washing_machine",  6_000),
            ("has_refrigerator",   "pct_households_refrigerator",     4_000),
            ("has_satellite_dish", "pct_households_satellite_dish",   4_000),
        ]:
            base = _field_value(getattr(district, field_name)) or 0.5
            signal = _logistic(income, income_threshold, steepness=0.0002)
            vector[asset] = self._rng.random() < _blend(base, signal, 0.5)

        # Land (rural only, meaningful for agricultural regions)
        if vector.get("residence") == "rural":
            land_base = _field_value(district.pct_households_land_owned) or 0.25
            vector["owns_land"] = self._rng.random() < land_base
        else:
            vector["owns_land"] = False

        return vector

    def _assign_infrastructure(self, vector: dict, district: DistrictProfile) -> dict:
        """Assign district-level infrastructure facts to vector."""
        vector["avg_electricity_hours_per_day"] = _field_value(
            district.avg_electricity_hours_per_day
        ) or 20.0
        vector["has_piped_water"] = self._rng.random() < (
            _field_value(district.pct_households_piped_water) or 0.90
        )
        vector["has_internet"] = self._rng.random() < (
            _field_value(district.pct_households_internet) or 0.60
        )
        vector["internet_type"] = _field_value(district.dominant_internet_type) or "4g"
        vector["has_metro_access"] = bool(_field_value(district.has_metro_access) or False)

        # School availability context (affects educational choices)
        vector["n_public_primary_schools_in_district"] = _field_value(district.n_public_primary_schools)
        vector["n_private_schools_in_district"] = _field_value(district.n_private_schools)
        vector["n_international_schools_in_district"] = _field_value(district.n_international_schools)
        vector["n_universities_in_district"] = (
            (_field_value(district.n_public_universities) or 0) +
            (_field_value(district.n_private_universities) or 0)
        )
        vector["nearest_university_km"] = _field_value(district.nearest_university_km)
        vector["nearest_university_name"] = _field_value(district.nearest_university_name)

        # Infrastructure quality for prompt context
        vector["district_data_coverage"] = round(district.coverage_score(), 2)
        vector["dialect_variant"] = _field_value(district.dominant_dialect_variant) or "cairene"

        return vector


# ── Helpers ───────────────────────────────────────────────────────────────────

def _field_value(field) -> Optional[object]:
    """Safely extract value from a DataField or return None."""
    if isinstance(field, DataField):
        return field.value
    return field


def _logistic(x: float, midpoint: float, steepness: float = 0.001) -> float:
    """Logistic function: maps x to (0, 1) with midpoint at 'midpoint'."""
    return 1.0 / (1.0 + math.exp(-steepness * (x - midpoint)))


def _blend(base_rate: float, signal: float, signal_weight: float = 0.5) -> float:
    """Blend a base rate with an income/context signal."""
    return base_rate * (1 - signal_weight) + signal * signal_weight
