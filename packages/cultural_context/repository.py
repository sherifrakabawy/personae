# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
CulturalContextRepository: country-level survey response style profiles.

Returns acquiescence bias notes and communication style guidance for prompt
injection, calibrated to the persona's specific demographic modifiers.

Used by PromptBuilder as the `acquiescence_note` parameter (appended to
the behavioural instruction layer).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


class CulturalContextRepository:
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
            logger.warning("CulturalContext: failed to load fixture for %s: %s", key, exc)
            return None

    def build_acquiescence_note(
        self,
        country_iso: str,
        residence: str,
        education: str,
        age: str,
        gender: str,
    ) -> str:
        """
        Return a prompt note about acquiescence bias and response style
        for this persona's demographic, or empty string if no fixture / low bias.
        """
        data = self._load(country_iso)
        if not data:
            return ""

        acq = data.get("acquiescence_bias", {})
        level = acq.get("level", "low")

        # Check if this persona's demographic has a stronger/weaker modifier
        mods = acq.get("demographic_modifiers", {})
        residence_norm = residence.lower()
        edu_norm = education.lower()

        # Determine effective level based on demographic
        if residence_norm == "urban" and edu_norm in ("secondary", "tertiary"):
            effective_level = mods.get("urban_tertiary_educated", level)
        elif residence_norm == "rural" and edu_norm in ("none", "primary"):
            effective_level = mods.get("rural_low_education", level)
        else:
            effective_level = level

        # Only inject for medium or higher acquiescence
        if effective_level == "low":
            return ""

        note = acq.get("survey_prompt_note", "")
        harmony = data.get("social_harmony_bias", {})
        harmony_note = harmony.get("survey_prompt_note", "") if harmony.get("level") in ("medium_high", "high") else ""

        parts = [p for p in [note, harmony_note] if p]
        return "\n".join(parts)
