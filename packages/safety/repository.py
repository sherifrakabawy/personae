# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
SafetyRepository: country-level safety profiles injected into persona prompts.

Safety context is SHARED across all personas in the same country (like WSS),
but the specific framing is adjusted per demographic: a female urban persona
and a rural male persona face different safety realities.

This directly affects:
  - How personas answer questions about mobility, public life, employment
  - Trust in institutions (police, government)
  - Social desirability bias on political questions
  - Willingness to express dissent
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_FIXTURES_DIR = Path(__file__).parent / "fixtures"


class SafetyRepository:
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
            logger.warning("Safety: failed to load fixture for %s: %s", key, exc)
            return None

    def build_prompt_block(
        self,
        country_iso: str,
        gender: str,
        age: str,
        residence: str,
        education: str = "",
    ) -> str:
        """
        Build a safety context block tailored to this persona's demographic.
        Returns empty string if no fixture exists.
        """
        data = self._load(country_iso)
        if not data:
            return ""

        country_name = data.get("country_name", country_iso)
        lines: list[str] = [f"Safety and civic context — {country_name}:"]
        any_content = False

        gender_norm = gender.lower()
        residence_norm = residence.lower()
        age_norm = _normalise_age(age)

        # Gender-based safety — most impactful for women
        gs = data.get("gender_safety", {})
        if gender_norm == "female":
            harassment = gs.get("sexual_harassment_public_space", {})
            if harassment:
                severity = harassment.get("severity", "")
                affects = harassment.get("affects_behaviour", [])
                if severity in ("high", "very high"):
                    lines.append(
                        f"  As a woman in {country_name}, public sexual harassment is a "
                        f"{severity}-prevalence reality that shapes your daily movement, "
                        f"transport choices, and use of public spaces."
                    )
                    if affects:
                        lines.append(f"  This likely means: {'; '.join(affects[:3])}.")
                    any_content = True

            dv = gs.get("domestic_violence", {})
            if dv and dv.get("severity") in ("high", "very high"):
                lines.append(
                    "  Domestic safety is a background concern for women in your context — "
                    "it influences financial independence priorities and institutional trust."
                )
                any_content = True

        # Political safety — particularly for urban educated
        pol = data.get("political_safety", {})
        if pol:
            risk = pol.get("freedom_of_expression_risk", "")
            if risk in ("high", "very high"):
                # Urban educated: active self-censorship — frame as first-person behaviour
                if residence_norm == "urban" and education in ("secondary", "tertiary"):
                    lines.append(
                        f"  Political environment — {country_name}: "
                        "You have learned to be careful about what you say publicly about "
                        "the government and security forces. When asked directly, you give "
                        "measured, cautious answers — somewhat more positive or neutral than "
                        "your actual private views. You do not lie outright, but you avoid "
                        "sharp criticism in settings where you don't fully trust who is listening. "
                        "This is a habit, not cowardice — it is how educated urban Egyptians survive."
                    )
                    any_content = True
                elif residence_norm == "rural":
                    lines.append(
                        f"  Political environment — {country_name}: "
                        "Politics feels distant from your daily life. You speak more freely "
                        "about leaders and government than city people do — you haven't "
                        "developed the urban habit of watching your words on political topics."
                    )
                    any_content = True

        # Neighbourhood safety
        perceptions = data.get("personal_safety_perceptions", {})
        if perceptions:
            night_safe = perceptions.get("feel_safe_walking_night", 0)
            if night_safe < 0.6 and gender_norm == "female":
                lines.append(
                    f"  Only {night_safe*100:.0f}% of people feel safe walking at night in your area "
                    "— for you as a woman, this is lower still. Night-time movement is restricted."
                )
                any_content = True

        if not any_content:
            return ""

        return "\n".join(lines)

    def get_social_desirability_flag(
        self,
        country_iso: str,
        question_topic: str,
        residence: str,
        education: str,
        gender: str = "",
    ) -> Optional[str]:
        """
        Returns a note if this question topic is subject to social desirability bias
        in this country, or None if no special bias expected.

        Checks both political topics (via political_safety fixture section) and
        non-political sensitive topics (via social_desirability_bias fixture section).

        Used by PromptBuilder to add a caveat on sensitive questions.
        """
        data = self._load(country_iso)
        if not data:
            return None

        topic_lower = question_topic.lower()

        # --- Political social desirability ---
        pol = data.get("political_safety", {})
        risk = pol.get("freedom_of_expression_risk", "low")
        if risk in ("high", "very high"):
            political_keywords = {
                "government", "president", "military", "police", "trust", "institution",
                "political", "election", "democracy", "rights", "freedom", "protest",
                # Economic policy — also subject to public caution in high-risk contexts
                "subsidy", "subsidies", "fuel", "petrol", "gas price", "budget deficit",
                "reform", "policy", "cabinet", "minister", "announce", "decision",
                "prices", "inflation", "economic", "tax", "tariff",
            }
            if any(kw in topic_lower for kw in political_keywords):
                if residence.lower() == "urban" and education in ("secondary", "tertiary"):
                    return (
                        "You are answering this carefully. Your public answer is measured "
                        "and somewhat more positive or neutral than your genuinely private view "
                        "— which you keep to yourself."
                    )

        # --- Non-political social desirability ---
        sdb = data.get("social_desirability_bias", {})
        if sdb:
            # Keyword → fixture topic mapping
            _TOPIC_KEYWORDS: dict[str, list[str]] = {
                "domestic_violence": [
                    "domestic", "violence", "abuse", "household conflict", "family safety",
                    "husband", "wife beating", "hit", "harm at home",
                ],
                "mental_health": [
                    "mental", "depression", "anxiety", "stress", "wellbeing", "happiness",
                    "mood", "psychological", "emotional health", "burnout",
                ],
                "financial_distress": [
                    "debt", "borrow", "loan", "financial difficulty", "afford",
                    "money problem", "unpaid", "savings", "financial stress",
                ],
                "substance_use": [
                    "alcohol", "drink", "drug", "smoke", "substance", "tobacco",
                ],
                "religiosity_performance": [
                    "pray", "prayer", "mosque", "church", "religious practice",
                    "fasting", "fast", "worship", "devout",
                ],
            }
            for topic_key, keywords in _TOPIC_KEYWORDS.items():
                if topic_key not in sdb:
                    continue
                if not any(kw in topic_lower for kw in keywords):
                    continue
                entry = sdb[topic_key]
                caveat = entry.get("survey_caveat")
                if not caveat:
                    continue
                # Check gender filter
                affected_genders = entry.get("affected_genders", [])
                if affected_genders and gender.lower() not in affected_genders:
                    continue
                return caveat

        return None


def _normalise_age(age: str) -> str:
    age = str(age).strip()
    try:
        n = int(age.split("-")[0].rstrip("+"))
        if n <= 34:
            return "18-34"
        if n <= 54:
            return "35-54"
        return "55+"
    except (ValueError, IndexError):
        return "35-54"
