# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""CohortSampler: samples N personas from a cohort's demographic distributions."""
from typing import Any, Optional
import pathlib
import json
import logging

import numpy as np

from personae.db.models import Cohort, Persona

logger = logging.getLogger(__name__)

# Income variation applied per-persona: ±fraction of segment baseline
_INCOME_VARIATION = 0.20

# Individual disposition phrases — paired (positive, negative) for each dimension.
# Sampled per-persona from a N(0,1) draw; strong positives/negatives pick a phrase.
_DISPOSITION_PAIRS = [
    (
        "You have had generally positive personal experiences with formal financial institutions.",
        "You have had a bad personal experience with a bank or financial institution in the past.",
    ),
    (
        "You are somewhat more optimistic about the future than most people around you.",
        "You tend to be more skeptical and cautious than most people you know.",
    ),
    (
        "You are more trusting of official institutions than the average person in your community.",
        "You are less trusting of official institutions than most people you know.",
    ),
    (
        "A family member or close friend has benefited from formal banking services.",
        "Someone in your social circle was harmed by or had a very negative experience with a bank.",
    ),
]

_DISPOSITION_THRESHOLD = 0.5  # |z| above this → add a disposition phrase


def _sample_individual_disposition(rng: np.random.Generator) -> str:
    """
    Draw a per-persona individual disposition signal to break demographic uniformity.
    Returns a one-sentence personal note, or empty string if not strong enough.
    """
    z = float(rng.normal(0, 1))
    if abs(z) < _DISPOSITION_THRESHOLD:
        return ""
    pair_idx = int(rng.integers(0, len(_DISPOSITION_PAIRS)))
    positive, negative = _DISPOSITION_PAIRS[pair_idx]
    return positive if z > 0 else negative


class CohortSampler:
    """Samples personas from a cohort definition using seeded numpy RNG."""

    def __init__(self, cohort: Cohort, base_seed: int = 42):
        self.cohort = cohort
        self.base_seed = base_seed
        self._life_profile: Optional[dict] = None  # loaded lazily

    def _load_life_profile(self, country_iso: str, segment_key: str) -> Optional[dict]:
        """Load cached SegmentLifeProfile from disk if available."""
        profiles_dir = (
            pathlib.Path(__file__).parents[4]
            / "packages" / "life_sim" / "profiles"
        )
        path = profiles_dir / f"{country_iso}_{segment_key}.json"
        if path.exists():
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning("Could not load life profile %s: %s", path, exc)
        return None

    def _infer_segment_key(self, attributes: dict) -> str:
        """Map persona attributes to a segment key matching life_sim conventions.

        Segment key format: {residence}_{age_band}_{wealth_tier}_{gender}
        e.g. urban_18_34_high_female, rural_55plus_low_male
        """
        residence = str(attributes.get("residence", "urban")).lower()
        if residence not in ("urban", "rural"):
            residence = "urban"

        age = attributes.get("age")
        if age is not None:
            age_str = str(age)
            try:
                age_int = int(age_str.split("-")[0].rstrip("+"))
                if age_int <= 34:
                    age_band = "18_34"
                elif age_int <= 54:
                    age_band = "35_54"
                else:
                    age_band = "55plus"
            except (ValueError, IndexError):
                age_band = "35_54"
        else:
            age_band = "35_54"

        # Normalise wealth_tier label → file-safe key component
        wealth_raw = str(attributes.get("wealth_tier", "lower_middle")).lower()
        _wealth_map = {
            "low": "low",
            "lower_middle": "lower_middle",
            "uppermiddle": "upper_middle",
            "upper_middle": "upper_middle",
            "high": "high",
        }
        wealth = _wealth_map.get(wealth_raw.replace(" ", "_"), "lower_middle")

        gender_raw = str(attributes.get("gender", "female")).lower()
        gender = "male" if gender_raw == "male" else "female"

        return f"{residence}_{age_band}_{wealth}_{gender}"

    def _resolve_dimensions(self, dimensions: list[dict], country: str) -> list[dict]:
        """
        Auto-merge census dimensions for any dimension not already specified.
        When cohort.country_context is set but certain dimensions (e.g. wealth_tier)
        are absent, this fills them in from the census fixture so samplers don't
        need to explicitly list all 11 dimensions.
        """
        if not country:
            return dimensions
        existing_names = {d.get("name") for d in dimensions if d.get("name")}
        import sys
        _monorepo = str(pathlib.Path(__file__).parents[4])
        if _monorepo not in sys.path:
            sys.path.insert(0, _monorepo)
        try:
            from packages.census.repository import CensusRepository
            census = CensusRepository()
            census_dims = census.get_dimensions(country)
            if census_dims:
                merged = census.merge_dimensions(census_dims, list(dimensions))
                return merged
        except Exception as exc:
            logger.warning("Could not auto-merge census dimensions for %s: %s", country, exc)
        return dimensions

    def sample(self) -> list[Persona]:
        """Return cohort.size Persona objects. Reproducible given the same base_seed."""
        personas = []
        country = self.cohort.country_context or ""
        dimensions = self._resolve_dimensions(self.cohort.demographic_dimensions or [], country)

        for i in range(self.cohort.size):
            seed = self.base_seed + i
            rng = np.random.default_rng(seed)
            attributes = self._sample_attributes(dimensions, rng)
            if country:
                attributes.setdefault("country", country)

            segment_key = self._infer_segment_key(attributes)

            # Load life profile once per (country, segment_key) pair
            cache_key = (country, segment_key)
            if not hasattr(self, "_profile_cache"):
                self._profile_cache: dict = {}
            if cache_key not in self._profile_cache:
                self._profile_cache[cache_key] = self._load_life_profile(country, segment_key)
            life_profile = self._profile_cache[cache_key]

            enrichment = self._build_enrichment(attributes, life_profile, rng)

            personas.append(
                Persona(
                    cohort_id=self.cohort.id,
                    attributes=attributes,
                    enrichment_text=enrichment,
                    seed=seed,
                )
            )
        return personas

    def _sample_attributes(
        self, dimensions: list[dict], rng: np.random.Generator
    ) -> dict[str, Any]:
        attributes: dict[str, Any] = {}
        for dim in dimensions:
            name = dim.get("name")
            if not name:
                continue
            dist = dim.get("distribution", "uniform")

            if dist == "categorical":
                categories = dim.get("categories", [])
                if not categories:
                    continue
                labels = [c["label"] for c in categories]
                weights = [c.get("weight", 1.0) for c in categories]
                total = sum(weights)
                probs = [w / total for w in weights]
                idx = int(rng.choice(len(labels), p=probs))
                attributes[name] = labels[idx]

            elif dist == "normal":
                mean = dim.get("mean", 40)
                std = dim.get("std", 10)
                low = dim.get("min", 0)
                high = dim.get("max", 120)
                val = rng.normal(mean, std)
                attributes[name] = int(np.clip(val, low, high))

            elif dist == "uniform":
                low = int(dim.get("min", 18))
                high = int(dim.get("max", 80))
                attributes[name] = int(rng.integers(low, high + 1))

            else:
                attributes[name] = dim.get("default")

        return attributes

    def _build_enrichment(
        self,
        attributes: dict,
        life_profile: Optional[dict],
        rng: np.random.Generator,
    ) -> str:
        if life_profile:
            return self._build_enrichment_from_profile(attributes, life_profile, rng)
        return self._build_basic_enrichment(attributes)

    def _build_basic_enrichment(self, attributes: dict) -> str:
        parts: list[str] = []
        if age := attributes.get("age"):
            parts.append(f"{age} years old")
        if gender := attributes.get("gender"):
            parts.append(str(gender).lower())
        country = self.cohort.country_context or attributes.get("country")
        if country:
            parts.append(f"from {country}")
        if education := attributes.get("education"):
            parts.append(f"with {education} education")
        if income := attributes.get("income"):
            parts.append(f"in the {income} income bracket")
        return ("A " + ", ".join(parts) + ".") if parts else "A survey respondent."

    def _build_enrichment_from_profile(
        self,
        attributes: dict,
        life_profile: dict,
        rng: np.random.Generator,
    ) -> str:
        """
        Build a rich enrichment string by combining the persona's sampled demographics
        with the segment life profile, applying individual stochastic variation.
        """
        narrative = life_profile.get("narrative_summary", "")
        archetype = life_profile.get("persona_archetype", "")

        # Apply income variation: ±_INCOME_VARIATION around segment baseline
        occ = life_profile.get("occupation", {})
        base_income = occ.get("monthly_net_income_usd", 0)
        if base_income:
            variation = 1.0 + rng.uniform(-_INCOME_VARIATION, _INCOME_VARIATION)
            individual_income = round(base_income * variation, 0)
        else:
            individual_income = None

        # Demographic overrides
        age = attributes.get("age")
        gender = attributes.get("gender")
        country = self.cohort.country_context or attributes.get("country", "")
        education = attributes.get("education")

        parts = [narrative] if narrative else []

        demo_parts = []
        if age:
            demo_parts.append(f"{age} years old")
        if gender:
            demo_parts.append(str(gender).lower())
        if education:
            demo_parts.append(f"{education} education")
        if individual_income:
            demo_parts.append(f"~${int(individual_income):,}/mo net income")
        if demo_parts:
            parts.append("Individual profile: " + ", ".join(demo_parts) + ".")

        if archetype:
            parts.append(f"Archetype: {archetype}.")

        # Add a per-persona individual disposition note to break demographic uniformity.
        # Drawn from a normal distribution seeded per-persona so it is reproducible
        # but varies across the cohort.
        disposition = _sample_individual_disposition(rng)
        if disposition:
            parts.append(disposition)

        return " ".join(parts) if parts else self._build_basic_enrichment(attributes)
