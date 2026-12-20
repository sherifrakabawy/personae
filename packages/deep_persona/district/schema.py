# SPDX-License-Identifier: AGPL-3.0-or-later
"""
District-level profile schema for Egypt.

Every field carries a DataField wrapper that records:
  - The value
  - Reliability level (census / survey / estimate / llm_sourced / flagged)
  - Source citation
  - Year of data
  - Notes / caveats

This means consumers can always ask: "how confident are we in this?"
and filter out low-reliability fields if needed.

Geographic unit: markaz (rural district) or hayy (urban sub-district)
~350 units cover all of Egypt at this level.

Data sources used (in order of reliability):
  1. CAPMAS Population Census 2017 — headcounts, housing, education enrollment
  2. CAPMAS HIECS 2019/20 — household income, expenditure, assets
  3. Ministry of Education annual statistics (EMIS) — school counts and types
  4. Ministry of Higher Education — university locations
  5. Egyptian Electricity Holding Company annual reports — reliability data
  6. MCIT Egypt digital indicators — internet penetration
  7. OpenStreetMap + WHO facility data — hospital/clinic proximity
  8. LLM synthesis from cited sources — fallback, flagged explicitly
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any


class Reliability(str, Enum):
    """
    Data reliability levels, from most to least trustworthy.

    CENSUS      — Direct from CAPMAS national census (headcounts, basic demographics)
    SURVEY      — From a rigorous probability sample survey (HIECS, Arab Barometer, DHS)
    OFFICIAL    — From a government ministry's published statistics (EMIS, EEHC, MCIT)
    ESTIMATE    — Derived/interpolated from reliable sources (e.g. district interpolated
                  from governorate data using population weights)
    LLM_SOURCED — LLM synthesis, but LLM cited a specific named source we can verify;
                  treat as estimate pending verification
    FLAGGED     — LLM synthesis without verifiable source, or data older than 10 years;
                  use with caution, do not present as factual
    MISSING     — No data available; value is None
    """
    CENSUS = "census"
    SURVEY = "survey"
    OFFICIAL = "official"
    ESTIMATE = "estimate"
    LLM_SOURCED = "llm_sourced"
    FLAGGED = "flagged"
    MISSING = "missing"

    @property
    def is_trustworthy(self) -> bool:
        return self in (self.CENSUS, self.SURVEY, self.OFFICIAL, self.ESTIMATE)

    @property
    def needs_verification(self) -> bool:
        return self in (self.LLM_SOURCED, self.FLAGGED)


@dataclass
class DataField:
    """
    A single data value with full provenance metadata.

    value:       The actual value (None if MISSING)
    reliability: Reliability enum
    source:      Citation string — must be specific (author/org + year + publication)
    year:        Year the data was collected/published
    notes:       Any caveats, methodology notes, or reasons for low reliability
    """
    value: Any
    reliability: Reliability
    source: str
    year: int
    notes: str = ""

    def __repr__(self):
        r = self.reliability.value
        return f"DataField({self.value!r}, {r}, {self.year})"

    @classmethod
    def missing(cls, notes: str = "") -> "DataField":
        return cls(
            value=None,
            reliability=Reliability.MISSING,
            source="",
            year=0,
            notes=notes,
        )

    @classmethod
    def flagged(cls, value: Any, source: str, year: int, notes: str = "") -> "DataField":
        return cls(value=value, reliability=Reliability.FLAGGED, source=source, year=year, notes=notes)

    @classmethod
    def llm_sourced(cls, value: Any, source: str, year: int, notes: str = "") -> "DataField":
        full_notes = f"LLM synthesis. {notes}".strip() if notes else "LLM synthesis."
        return cls(value=value, reliability=Reliability.LLM_SOURCED, source=source, year=year, notes=full_notes)

    @classmethod
    def census(cls, value: Any, year: int = 2017, notes: str = "") -> "DataField":
        return cls(
            value=value,
            reliability=Reliability.CENSUS,
            source="CAPMAS Population Census",
            year=year,
            notes=notes,
        )

    @classmethod
    def survey(cls, value: Any, source: str, year: int, notes: str = "") -> "DataField":
        return cls(value=value, reliability=Reliability.SURVEY, source=source, year=year, notes=notes)

    @classmethod
    def official(cls, value: Any, source: str, year: int, notes: str = "") -> "DataField":
        return cls(value=value, reliability=Reliability.OFFICIAL, source=source, year=year, notes=notes)

    @classmethod
    def estimate(cls, value: Any, source: str, year: int, notes: str = "") -> "DataField":
        return cls(value=value, reliability=Reliability.ESTIMATE, source=source, year=year, notes=notes)


@dataclass
class DistrictProfile:
    """
    Full district-level profile for an Egyptian markaz or hayy.

    Every numeric/categorical field is a DataField, not a bare value,
    so reliability is always queryable.

    Sections:
      Geography         — identity and location
      Population        — headcounts and composition
      Economy           — income, assets, employment
      Housing           — ownership, type, crowding
      Education         — school count/type, enrollment, literacy
      Health            — facilities, access, outcomes
      Infrastructure    — electricity, water, internet, transport
      Social            — religion, political profile
    """

    # ── Identity ──────────────────────────────────────────────────────────────
    code: str                        # CAPMAS district code (e.g. "31-01")
    name_ar: str
    name_en: str
    governorate_code: str
    governorate_name_en: str
    cluster: str                     # one of our 6 clusters
    unit_type: str                   # "markaz" | "hayy" | "city"

    # ── Population ────────────────────────────────────────────────────────────
    population_total: DataField                  # total population
    population_adult_18plus: DataField           # 18+ adults (for persona sampling weight)
    population_density_per_km2: DataField
    sex_ratio_males_per_100_females: DataField
    avg_household_size: DataField
    pct_under_18: DataField
    pct_65_plus: DataField
    pct_christian: DataField                     # critical for persona diversity

    # ── Economy ───────────────────────────────────────────────────────────────
    # Income
    median_household_income_egp_monthly: DataField
    mean_household_income_egp_monthly: DataField
    income_log_mean: DataField          # ln(income) for log-normal sampling
    income_log_std: DataField           # std of ln(income)
    income_gini: DataField              # within-district inequality
    poverty_rate_pct: DataField         # % below national poverty line
    extreme_poverty_rate_pct: DataField

    # Assets (% of households owning)
    pct_households_car: DataField
    pct_households_motorcycle: DataField
    pct_households_own_home: DataField
    pct_households_land_owned: DataField   # rural districts mainly
    pct_households_washing_machine: DataField
    pct_households_refrigerator: DataField
    pct_households_ac: DataField
    pct_households_satellite_dish: DataField

    # Employment
    unemployment_rate_pct: DataField
    pct_informal_employment: DataField
    dominant_occupation_sector: DataField   # "agriculture" | "manufacturing" | "services" | "government" | "mixed"
    pct_government_employees: DataField
    remittance_receiving_pct: DataField     # % of households receiving remittances

    # ── Housing ───────────────────────────────────────────────────────────────
    pct_informal_housing: DataField         # ashwa'iyyat / unauthorized construction
    avg_rooms_per_dwelling: DataField
    pct_overcrowded: DataField              # >3 persons/room
    dominant_housing_type: DataField        # "apartment" | "house" | "informal" | "rural_house"

    # ── Education ─────────────────────────────────────────────────────────────
    # Literacy
    literacy_rate_pct: DataField
    literacy_rate_female_pct: DataField
    literacy_rate_male_pct: DataField

    # Schools — counts
    n_public_primary_schools: DataField
    n_public_preparatory_schools: DataField    # middle school
    n_public_secondary_schools: DataField      # thanawiyya amma
    n_technical_secondary_schools: DataField   # vocational/technical
    n_private_schools: DataField               # private (includes language schools)
    n_language_schools: DataField              # Arabic + foreign language instruction
    n_international_schools: DataField         # IB, British, American curricula
    n_religious_schools_azhar: DataField       # Al-Azhar system schools
    n_special_needs_schools: DataField

    # Universities and higher education
    n_public_universities: DataField
    n_private_universities: DataField
    n_higher_institutes: DataField             # higher technical institutes
    n_azhar_faculties: DataField
    university_names: DataField                # list[str] of university names
    nearest_university_name: DataField         # if none in district
    nearest_university_km: DataField

    # Enrollment and outcomes
    primary_enrollment_rate_pct: DataField
    secondary_enrollment_rate_pct: DataField
    university_enrollment_per_1000: DataField
    avg_thanawiyya_score: DataField            # district average on tawjihi/thanawiyya
    school_dropout_rate_pct: DataField

    # Quality proxies
    avg_students_per_classroom: DataField
    pct_schools_with_lab: DataField
    pct_schools_with_library: DataField
    pct_schools_with_internet: DataField

    # ── Health ────────────────────────────────────────────────────────────────
    n_public_hospitals: DataField
    n_private_hospitals: DataField
    n_health_units: DataField                  # وحدة صحية (primary care)
    n_clinics_insured: DataField               # Health Insurance Organization clinics
    hospital_beds_per_1000: DataField
    doctors_per_1000: DataField
    nearest_hospital_km: DataField
    infant_mortality_rate: DataField
    maternal_mortality_rate: DataField
    pct_births_in_facility: DataField

    # ── Infrastructure ────────────────────────────────────────────────────────
    # Electricity
    pct_households_electricity: DataField
    avg_electricity_hours_per_day: DataField   # key for lived experience
    avg_annual_outage_hours: DataField

    # Water and sanitation
    pct_households_piped_water: DataField
    pct_households_sewage_network: DataField
    water_quality_index: DataField             # 0-1, derived from health/env reports

    # Internet and communications
    pct_households_internet: DataField
    pct_households_broadband: DataField        # fixed broadband
    dominant_internet_type: DataField          # "fiber" | "4g" | "3g" | "2g" | "none"
    avg_download_speed_mbps: DataField

    # Transport
    has_metro_access: DataField                # Cairo metro only currently
    has_railway_station: DataField
    has_bus_terminal: DataField
    avg_commute_time_minutes: DataField        # to nearest major employment center
    road_quality_index: DataField              # 0-1, derived from transport ministry

    # ── Social / Political ────────────────────────────────────────────────────
    dominant_dialect_variant: DataField        # "cairene" | "sa'idi" | "delta" | "alexandrian" | etc.
    tribal_structure_present: DataField        # bool — relevant for Upper Egypt/Sinai
    historical_political_lean: DataField       # from election results analysis
    sectarian_tension_index: DataField         # 0-1, from incident reports (flagged reliability)

    def reliability_summary(self) -> dict:
        """
        Returns count of fields by reliability level.
        Useful for knowing how complete/trustworthy a district profile is.
        """
        from collections import Counter
        counts = Counter()
        for fname, fval in self.__dict__.items():
            if isinstance(fval, DataField):
                counts[fval.reliability.value] += 1
        return dict(counts)

    def flagged_fields(self) -> list[tuple[str, DataField]]:
        """Returns list of (field_name, DataField) for all low-reliability fields."""
        return [
            (fname, fval)
            for fname, fval in self.__dict__.items()
            if isinstance(fval, DataField)
            and fval.reliability in (Reliability.FLAGGED, Reliability.LLM_SOURCED, Reliability.MISSING)
        ]

    def coverage_score(self) -> float:
        """
        Fraction of fields that have trustworthy data (not flagged/missing).
        1.0 = fully covered by reliable sources.
        """
        fields = [(fname, fval) for fname, fval in self.__dict__.items() if isinstance(fval, DataField)]
        if not fields:
            return 0.0
        trustworthy = sum(1 for _, f in fields if f.reliability.is_trustworthy)
        return trustworthy / len(fields)
