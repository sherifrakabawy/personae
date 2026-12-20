# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Hard constraints for joint distributions verified from survey data.

Each constraint is a predicate on a demographic vector (dict) plus
a conditional probability override.

Sources verified Apr 2026:
  - Christians in Egypt: ~80% urban (CAPMAS / academic literature)
  - Upper Egypt: more conservative (Arab Barometer regional breakdowns)
  - Education × political: AB Wave 7 cross-tab
  - Rural women: lowest education (CAPMAS gender + residence cross-tab)
  - Media by age: AB Wave 7 Q409 + Q421
  - Trust in army: AB Wave 5 Q201B_6
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable


@dataclass
class HardConstraint:
    name: str
    condition: Callable[[dict], bool]
    dimension: str
    adjustment: dict | Callable[[dict], dict]
    description: str

    def get_adjustment(self, vector: dict) -> dict:
        if callable(self.adjustment):
            return self.adjustment(vector)
        return self.adjustment


EGYPT_CONSTRAINTS: list[HardConstraint] = [

    HardConstraint(
        name="christians_are_urban",
        condition=lambda v: v.get("religion") == "christian_coptic",
        dimension="residence",
        adjustment={"urban": 0.80, "peri_urban": 0.12, "rural": 0.08},
        description="Coptic Christians ~80% urban. Source: CAPMAS + academic ethnography.",
    ),

    HardConstraint(
        name="christians_concentrated_cairo_delta_minya",
        condition=lambda v: v.get("religion") == "christian_coptic",
        dimension="governorate_cluster",
        adjustment={
            "greater_cairo": 0.35, "alexandria": 0.10, "nile_delta": 0.20,
            "canal_zone": 0.03, "upper_egypt": 0.30, "frontier": 0.02,
        },
        description="Coptic geographic distribution. Source: CAPMAS / Pew.",
    ),

    HardConstraint(
        name="upper_egypt_more_conservative",
        condition=lambda v: v.get("governorate_cluster") == "upper_egypt",
        dimension="religiosity",
        adjustment={"religious": 0.58, "somewhat_religious": 0.38, "not_religious": 0.04},
        description="Upper Egypt more religiously conservative. Source: AB Wave 7 regional.",
    ),

    HardConstraint(
        name="cairo_less_religious",
        condition=lambda v: v.get("governorate_cluster") == "greater_cairo",
        dimension="religiosity",
        adjustment={"religious": 0.38, "somewhat_religious": 0.55, "not_religious": 0.07},
        description="Cairo skews less conservative. Source: AB Wave 7.",
    ),

    HardConstraint(
        name="university_educated_more_opposition",
        condition=lambda v: v.get("education") == "university_plus",
        dimension="political_orientation",
        adjustment={
            "strongly_pro_regime": 0.08, "pro_regime": 0.22, "apolitical": 0.35,
            "mild_opposition": 0.24, "active_opposition": 0.11,
        },
        description="University-educated more likely apolitical/opposition. Source: AB Wave 7.",
    ),

    HardConstraint(
        name="illiterate_pro_regime",
        condition=lambda v: v.get("education") in ("illiterate", "elementary"),
        dimension="political_orientation",
        adjustment={
            "strongly_pro_regime": 0.28, "pro_regime": 0.40, "apolitical": 0.25,
            "mild_opposition": 0.05, "active_opposition": 0.02,
        },
        description="Lower education → higher regime support. Source: AB Wave 7.",
    ),

    HardConstraint(
        name="rural_women_low_education",
        condition=lambda v: v.get("residence") == "rural" and v.get("gender") == "female",
        dimension="education",
        adjustment={
            "illiterate": 0.35, "elementary": 0.15, "preparatory": 0.12,
            "secondary": 0.25, "technical_diploma": 0.05, "university_plus": 0.08,
        },
        description="Rural women lower educational attainment. Source: CAPMAS.",
    ),

    HardConstraint(
        name="young_urban_social_media",
        condition=lambda v: v.get("age") == "18-29" and v.get("residence") == "urban",
        dimension="media_primary_platform",
        adjustment={
            "television": 0.20, "social_media": 0.55, "in_person": 0.10,
            "radio": 0.01, "newspapers": 0.01, "no_media": 0.13,
        },
        description="Young urban Egyptians: social media primary. Source: AB Wave 7 Q409+Q421.",
    ),

    HardConstraint(
        name="older_rural_tv",
        condition=lambda v: v.get("age") in ("45-59", "60+") and v.get("residence") == "rural",
        dimension="media_primary_platform",
        adjustment={
            "television": 0.72, "social_media": 0.05, "in_person": 0.12,
            "radio": 0.03, "newspapers": 0.01, "no_media": 0.07,
        },
        description="Older rural Egyptians: TV dominant. Source: AB Wave 7.",
    ),

    HardConstraint(
        name="mahraganat_young_informal",
        condition=lambda v: (
            v.get("age") == "18-29"
            and v.get("employment") in ("informal_employed", "unemployed")
        ),
        dimension="music_generation",
        adjustment={
            "classical_arabic": 0.03, "nineties_pop": 0.08, "2000s_pop": 0.12,
            "current_pop": 0.28, "mahraganat": 0.35, "religious_only": 0.14,
        },
        description="Mahraganat most popular among young informal workers.",
    ),

    HardConstraint(
        name="ahly_stronger_in_cairo",
        condition=lambda v: v.get("governorate_cluster") == "greater_cairo",
        dimension="football_club",
        adjustment={
            "ahly": 0.45, "zamalek": 0.32, "ismaily": 0.03,
            "ittihad_alex": 0.02, "regional_other": 0.03, "no_interest": 0.15,
        },
        description="Al-Ahly based in Cairo, stronger support there. Source: YouGov 2019.",
    ),

    HardConstraint(
        name="women_lower_football_interest",
        condition=lambda v: v.get("gender") == "female",
        dimension="football_club",
        adjustment={
            "ahly": 0.25, "zamalek": 0.18, "ismaily": 0.03,
            "ittihad_alex": 0.02, "regional_other": 0.03, "no_interest": 0.49,
        },
        description="Women lower football fandom. Source: YouGov Egypt 2019.",
    ),

    # Trust constraint: upper Egypt more pro-army
    HardConstraint(
        name="upper_egypt_high_army_trust",
        condition=lambda v: v.get("governorate_cluster") == "upper_egypt",
        dimension="trust_in_army",
        adjustment={
            "high_trust": 0.70, "medium_trust": 0.22, "low_trust": 0.05, "no_trust": 0.03,
        },
        description="Upper Egypt higher army trust. Source: AB Wave 5 regional.",
    ),
]


def get_constraints_for_dimension(dimension: str) -> list[HardConstraint]:
    return [c for c in EGYPT_CONSTRAINTS if c.dimension == dimension]


def get_active_constraints(vector: dict, dimension: str) -> list[HardConstraint]:
    return [
        c for c in EGYPT_CONSTRAINTS
        if c.dimension == dimension and c.condition(vector)
    ]
