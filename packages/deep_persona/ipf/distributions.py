# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Egypt demographic and cultural marginal distributions.

All values are sourced from:
  - CAPMAS census / UN World Population Prospects 2024
  - Arab Barometer Egypt Wave 7 (2022)
  - World Values Survey Egypt Wave 7
  - Pew Research Center (religion)
  - YouGov Egypt 2019 (football)
  - World Bank / ILO (economic)

Each dimension has:
  categories: list of labels
  weights:    matching list of probabilities (must sum to 1.0)
  source:     citation string
  confidence: "high" | "medium" | "low"
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class DimensionSpec:
    name: str
    categories: list[str]
    weights: list[float]
    source: str
    confidence: str = "high"

    def __post_init__(self):
        assert len(self.categories) == len(self.weights), \
            f"{self.name}: categories/weights length mismatch"
        total = sum(self.weights)
        assert abs(total - 1.0) < 0.02, \
            f"{self.name}: weights sum to {total}, expected 1.0"


class EgyptDistributions:
    """
    Marginal distributions for Egypt (18+ adult population).

    Usage:
        dims = EgyptDistributions.all()
        for dim in dims:
            print(dim.name, dim.categories, dim.weights)
    """

    # ── Structural dimensions (CAPMAS / UN) ──────────────────────────────────

    AGE = DimensionSpec(
        name="age",
        categories=["18-29", "30-44", "45-59", "60+"],
        weights=[0.31, 0.33, 0.22, 0.14],
        source="UN World Population Prospects 2024, Egypt 18+ adults — verified Apr 2026",
        confidence="high",
    )

    GENDER = DimensionSpec(
        name="gender",
        categories=["male", "female"],
        weights=[0.51, 0.49],
        source="CAPMAS 2023",
        confidence="high",
    )

    RESIDENCE = DimensionSpec(
        name="residence",
        categories=["urban", "peri_urban", "rural"],
        weights=[0.43, 0.14, 0.43],
        source="World Bank WDI 2023 / CAPMAS",
        confidence="high",
    )

    GOVERNORATE_CLUSTER = DimensionSpec(
        name="governorate_cluster",
        categories=[
            "greater_cairo",    # Cairo + Giza + Qalyubia
            "alexandria",
            "nile_delta",       # Gharbia, Dakahlia, Sharqia, Beheira, Kafr el-Sheikh, Monufia, Damietta
            "canal_zone",       # Suez, Ismailia, Port Said
            "upper_egypt",      # Minya, Assiut, Sohag, Qena, Luxor, Aswan, Beni Suef, Faiyum
            "frontier",         # Matrouh, South Sinai, North Sinai, New Valley, Red Sea
        ],
        weights=[0.22, 0.06, 0.28, 0.04, 0.36, 0.04],
        source="CAPMAS Population Census 2017 + UN 2024 estimates",
        confidence="high",
    )

    EDUCATION = DimensionSpec(
        name="education",
        categories=["illiterate", "elementary", "preparatory", "secondary", "technical_diploma", "university_plus"],
        weights=[0.21, 0.10, 0.08, 0.40, 0.06, 0.15],
        source="Arab Barometer Egypt Wave 7 (2022), Q1003 — n=2044, verified Apr 2026. "
               "No formal=20.6%, Elementary=10.1%, Preparatory=8.2%, Secondary=39.8%, "
               "Technical=5.6%, BA+=15.4%",
        confidence="high",
    )

    WEALTH_TIER = DimensionSpec(
        name="wealth_tier",
        categories=["very_low", "low", "lower_middle", "middle", "upper_middle", "high"],
        weights=[0.12, 0.20, 0.28, 0.22, 0.13, 0.05],
        source="World Bank Egypt poverty data 2022 / CAPMAS HIECS",
        confidence="medium",
    )

    EMPLOYMENT = DimensionSpec(
        name="employment",
        categories=[
            "formal_employed",
            "informal_employed",
            "self_employed",
            "government_employee",
            "unemployed",
            "homemaker",
            "student",
            "retired",
        ],
        weights=[0.08, 0.24, 0.16, 0.20, 0.05, 0.15, 0.07, 0.05],
        source="CAPMAS 2024 labor force + ILO informal employment 2020 — rebased to adult pop, verified Apr 2026",
        confidence="medium",
    )

    MARITAL_STATUS = DimensionSpec(
        name="marital_status",
        categories=["single", "married", "divorced", "widowed"],
        weights=[0.28, 0.62, 0.04, 0.06],
        source="CAPMAS 2023 demographic survey",
        confidence="high",
    )

    # ── Religious dimensions ─────────────────────────────────────────────────

    RELIGION = DimensionSpec(
        name="religion",
        categories=["muslim_sunni", "christian_coptic", "other"],
        weights=[0.905, 0.090, 0.005],
        source="Pew Research Center 2020 / CAPMAS (official figure ~10% Christian)",
        confidence="high",
    )

    RELIGIOSITY = DimensionSpec(
        name="religiosity",
        categories=["religious", "somewhat_religious", "not_religious"],
        weights=[0.47, 0.50, 0.03],
        source="Arab Barometer Egypt Wave 7 (2022), Q609 — n=2044, verified Apr 2026. "
               "Religious=46.3%, Somewhat=49.1%, Not=3.1% (excl DK/refused)",
        confidence="high",
    )

    # ── Political / attitudinal dimensions (Arab Barometer) ─────────────────

    POLITICAL_ORIENTATION = DimensionSpec(
        name="political_orientation",
        categories=["strongly_pro_regime", "pro_regime", "apolitical", "mild_opposition", "active_opposition"],
        weights=[0.18, 0.32, 0.35, 0.11, 0.04],
        source="Arab Barometer Egypt Wave 7 (2022), derived from trust/satisfaction items",
        confidence="medium",
    )

    TRUST_IN_ARMY = DimensionSpec(
        name="trust_in_army",
        categories=["high_trust", "medium_trust", "low_trust", "no_trust"],
        weights=[0.60, 0.29, 0.06, 0.05],
        source="Arab Barometer Egypt Wave 5 (2018), Q201B_6 — n=1199, verified Apr 2026. "
               "Great trust=60.1%, Some=28.5%, Little=6.5%, None=4.7%. "
               "Note: not asked in Wave 7 Egypt; using Wave 5 as latest available.",
        confidence="high",
    )

    INSTITUTIONAL_TRUST = DimensionSpec(
        name="institutional_trust_level",
        categories=["high", "medium", "low"],
        weights=[0.30, 0.40, 0.30],
        source="Arab Barometer Egypt Wave 7 (2022), composite",
        confidence="medium",
    )

    # ── Media / digital dimensions ───────────────────────────────────────────

    MEDIA_PRIMARY_PLATFORM = DimensionSpec(
        name="media_primary_platform",
        categories=["television", "social_media", "in_person", "radio", "newspapers", "no_media"],
        weights=[0.56, 0.23, 0.12, 0.02, 0.01, 0.06],
        source="Arab Barometer Egypt Wave 7 (2022), Q421 — n=2044, verified Apr 2026. "
               "TV=56.0%, Social media=23.2%, In-person=12.0%, Radio=1.8%, "
               "Newspapers=0.7%, Other/none=6.3%. "
               "Note: 46% of Egyptians don't use internet at all (Q409).",
        confidence="high",
    )

    ECHO_CHAMBER = DimensionSpec(
        name="echo_chamber_score",
        categories=["low", "medium", "high", "very_high"],
        weights=[0.15, 0.30, 0.35, 0.20],
        source="Derived from education + platform + political orientation correlations",
        confidence="low",
    )

    # ── Cultural dimensions (social media derived — to be updated by Cultural Atlas) ──

    FOOTBALL_CLUB = DimensionSpec(
        name="football_club",
        categories=["ahly", "zamalek", "ismaily", "ittihad_alex", "regional_other", "no_interest"],
        weights=[0.37, 0.29, 0.06, 0.04, 0.06, 0.18],
        source="YouGov Egypt 2019 / Twitter engagement analysis (estimate)",
        confidence="low",  # will be updated by Cultural Atlas
    )

    FOOTBALL_EMOTIONAL_INVESTMENT = DimensionSpec(
        name="football_emotional_investment",
        categories=["casual", "moderate", "passionate", "obsessive"],
        weights=[0.20, 0.35, 0.30, 0.15],
        source="Estimated from engagement data (to be calibrated)",
        confidence="low",
    )

    MUSIC_GENERATION = DimensionSpec(
        name="music_generation",
        categories=["classical_arabic", "nineties_pop", "2000s_pop", "current_pop", "mahraganat", "religious_only"],
        weights=[0.08, 0.18, 0.22, 0.24, 0.14, 0.14],
        source="YouTube/Facebook engagement analysis (estimate, to be calibrated by Cultural Atlas)",
        confidence="low",
    )

    @classmethod
    def all(cls) -> list[DimensionSpec]:
        """Return all defined dimension specs."""
        return [
            v for v in cls.__dict__.values()
            if isinstance(v, DimensionSpec)
        ]

    @classmethod
    def structural(cls) -> list[DimensionSpec]:
        """High-confidence structural dimensions for IPF core."""
        return [d for d in cls.all() if d.confidence == "high"]

    @classmethod
    def by_name(cls, name: str) -> DimensionSpec:
        for d in cls.all():
            if d.name == name:
                return d
        raise KeyError(f"No dimension named '{name}'")
