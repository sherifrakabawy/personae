# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
HealthRepository: maps WHO-grounded demographic health profiles to persona attributes.

For each persona, returns:
  - A list of likely health conditions (probabilistically sampled from demographic data)
  - Healthcare access level
  - A health context string for prompt injection

The health profile affects survey responses — a person with diabetes and no insurance
will answer health policy questions, financial stress questions, and daily routine
questions differently than a healthy, insured person.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


class HealthRepository:
    def __init__(self, fixtures_dir: Optional[Path] = None):
        self._dir = fixtures_dir or _FIXTURES_DIR
        self._cache: dict[str, dict] = {}

    def _load(self, country_iso: str) -> Optional[dict]:
        key = country_iso.upper()
        if key in self._cache:
            return self._cache[key]
        path = self._dir / f"{key.lower()}.yaml"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
            self._cache[key] = data
            return data
        except Exception as exc:
            logger.warning("Health: failed to load fixture for %s: %s", key, exc)
            return None

    def sample_conditions(
        self,
        country_iso: str,
        age: str,
        gender: str,
        residence: str,
        wealth_tier: str,
        persona_seed: int = 0,
    ) -> list[str]:
        """
        Probabilistically sample health conditions for a persona.

        Uses the demographic modifiers from the fixture to compute a
        per-condition probability, then samples using the persona seed
        for reproducibility.
        """
        data = self._load(country_iso)
        if not data:
            return []

        conditions_data = data.get("conditions", {})
        rng = random.Random(persona_seed + hash("health"))

        # Normalise age band
        age_band = _normalise_age(age)
        gender_norm = gender.lower()
        residence_norm = residence.lower()

        sampled: list[str] = []

        for condition_key, cdata in conditions_data.items():
            base_probs = cdata.get("by_age", {})
            base_p = base_probs.get(age_band, 0.0)
            if base_p == 0.0:
                continue

            # Apply gender modifier
            gender_mods = cdata.get("by_gender_modifier", {})
            base_p += gender_mods.get(gender_norm, 0.0)

            # Apply residence modifier
            res_mods = cdata.get("by_residence_modifier", {})
            base_p += res_mods.get(residence_norm, 0.0)

            # Clamp to valid probability
            p = max(0.0, min(1.0, base_p))

            if rng.random() < p:
                sampled.append(condition_key.replace("_", " "))

        return sampled

    def get_access_level(
        self,
        country_iso: str,
        wealth_tier: str,
    ) -> dict:
        """Return the healthcare access profile for a wealth tier."""
        data = self._load(country_iso)
        if not data:
            return {}
        access = data.get("healthcare_access", {}).get("by_wealth_tier", {})
        tier_norm = wealth_tier.lower().replace("-", "_").replace(" ", "_")
        return access.get(tier_norm, {})

    def build_prompt_block(
        self,
        country_iso: str,
        age: str,
        gender: str,
        residence: str,
        wealth_tier: str,
        persona_seed: int = 0,
    ) -> str:
        """
        Build a health context block for prompt injection.
        Returns empty string if no fixture or no conditions.
        """
        conditions = self.sample_conditions(
            country_iso=country_iso,
            age=age,
            gender=gender,
            residence=residence,
            wealth_tier=wealth_tier,
            persona_seed=persona_seed,
        )
        access = self.get_access_level(country_iso, wealth_tier)

        if not conditions and not access:
            return ""

        lines = ["Your health context:"]

        if conditions:
            cond_str = ", ".join(conditions)
            lines.append(
                f"  You live with the following health conditions: {cond_str}. "
                f"These are background facts that shape your daily life, energy levels, "
                f"and financial stress — mention them when relevant but don't make every "
                f"answer about them."
            )
        else:
            lines.append("  No significant chronic health conditions.")

        if access:
            access_type = access.get("primary_care_access", "")
            insured = access.get("insurance_coverage_pct", 0)
            oop = access.get("avg_out_of_pocket_pct_income", 0)
            risk = access.get("catastrophic_expenditure_risk", "")
            if access_type:
                ins_desc = f"insured" if insured >= 0.5 else "not insured or partially insured"
                lines.append(
                    f"  Healthcare access: {access_type.replace('_', ' ')} ({ins_desc}). "
                    f"Health spending is ~{oop*100:.0f}% of your income. "
                    f"Catastrophic health cost risk: {risk}."
                )

        return "\n".join(lines)


def _normalise_age(age: str) -> str:
    age = str(age).strip()
    if age in ("18-34", "35-54", "55+"):
        return age
    try:
        n = int(age.split("-")[0].rstrip("+"))
        if n <= 34:
            return "18-34"
        if n <= 54:
            return "35-54"
        return "55+"
    except (ValueError, IndexError):
        return "35-54"
