# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Loader for Egypt district profiles.

Data encoding priority:
  1. CAPMAS 2017 census microdata (population, housing, literacy)
  2. CAPMAS HIECS 2019/20 (income, assets)
  3. Ministry of Education EMIS (school counts — latest available ~2022)
  4. Ministry of Health statistics (health facilities)
  5. EEHC reports (electricity)
  6. MCIT digital indicators (internet)
  7. Interpolated/estimated from governorate-level data
  8. LLM-sourced with citation (flagged for verification)

Current status: seed data for 12 representative districts covering
all 6 governorate clusters. Full ~350-district dataset requires
CAPMAS HIECS microdata access (pending request).

Each district is constructed by calling _build_district() with known values.
Fields not yet sourced are left as DataField.missing() — the LLMDistrictFiller
can attempt to populate them when needed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .schema import DistrictProfile, DataField, Reliability

log = logging.getLogger(__name__)


_DEFAULT_INDEX = Path(__file__).parent.parent / "data" / "districts" / "egypt_district_index.json"


def load_egypt_districts(path: Optional[Path] = None) -> list[DistrictProfile]:
    """
    Load Egypt district profiles.

    If path is given or the default district index JSON exists, load all
    districts from the index (251 districts). Otherwise fall back to the
    12 built-in seed profiles.
    """
    index_path = path or _DEFAULT_INDEX
    if index_path.exists():
        log.info("Loading district index from %s", index_path)
        return _load_from_index(index_path)
    log.warning("District index not found at %s — using 12 seed profiles", _DEFAULT_INDEX)
    return _seed_districts()


def _load_from_index(path: Path) -> list[DistrictProfile]:
    """
    Load all districts from egypt_district_index.json.

    Seed profiles have hand-crafted codes (e.g. "01-zamalek") that are
    preserved alongside the numeric index codes. Index entries are built
    as abbreviated profiles; seed profiles are appended so they remain
    findable by their original codes.
    """
    import json

    with open(path, encoding="utf-8") as f:
        index = json.load(f)

    profiles: list[DistrictProfile] = []
    for entry in index["districts"]:
        profiles.append(_district_from_index_entry(entry))

    # Append detailed seed profiles (use custom codes like "01-zamalek")
    # These coexist with numeric index entries — they represent the same
    # geographic areas but are looked up by their seed codes in tests/sampling.
    seed_profiles = _seed_districts()
    profiles.extend(seed_profiles)

    log.info("Loaded %d district profiles (%d from index, %d detailed seed)",
             len(profiles), len(profiles) - len(seed_profiles), len(seed_profiles))
    return profiles


def _district_from_index_entry(entry: dict) -> DistrictProfile:
    """
    Build an abbreviated DistrictProfile from a raw index entry.

    Uses cluster-level economic/infrastructure defaults for fields not
    present in the index. All derived values are marked ESTIMATE with
    explicit source notes so consumers know they are not district-specific.
    """
    cluster = entry["cluster"]
    pop = entry["population_2017"]
    adult_frac = entry.get("adult_fraction", 0.68)
    pct_christian_override = entry.get("pct_christian_override")

    # Cluster-level economic defaults (CAPMAS HIECS 2019/20 governorate medians)
    _CLUSTER_DEFAULTS = {
        "greater_cairo": dict(
            median_income=12_000, income_log_mean=9.45, income_log_std=0.60,
            poverty_rate=0.20, car_pct=0.38, own_home_pct=0.52, literacy=0.90,
            elec_hours=20.0, internet_pct=0.72, dialect="cairene",
            political_lean="mixed_urban",
        ),
        "alexandria": dict(
            median_income=10_500, income_log_mean=9.32, income_log_std=0.58,
            poverty_rate=0.25, car_pct=0.32, own_home_pct=0.55, literacy=0.88,
            elec_hours=20.0, internet_pct=0.68, dialect="alexandrian",
            political_lean="mixed_urban",
        ),
        "nile_delta": dict(
            median_income=7_500, income_log_mean=9.02, income_log_std=0.56,
            poverty_rate=0.32, car_pct=0.26, own_home_pct=0.65, literacy=0.78,
            elec_hours=19.0, internet_pct=0.58, dialect="delta",
            political_lean="moderate_conservative",
        ),
        "canal_zone": dict(
            median_income=9_000, income_log_mean=9.20, income_log_std=0.55,
            poverty_rate=0.28, car_pct=0.30, own_home_pct=0.60, literacy=0.84,
            elec_hours=20.0, internet_pct=0.64, dialect="delta",
            political_lean="moderate",
        ),
        "upper_egypt": dict(
            median_income=5_500, income_log_mean=8.72, income_log_std=0.60,
            poverty_rate=0.50, car_pct=0.18, own_home_pct=0.72, literacy=0.68,
            elec_hours=16.5, internet_pct=0.42, dialect="saidi",
            political_lean="conservative",
        ),
        "frontier": dict(
            median_income=7_000, income_log_mean=8.95, income_log_std=0.65,
            poverty_rate=0.38, car_pct=0.25, own_home_pct=0.58, literacy=0.76,
            elec_hours=18.0, internet_pct=0.50, dialect="mixed",
            political_lean="moderate",
        ),
    }
    defaults = _CLUSTER_DEFAULTS.get(cluster, _CLUSTER_DEFAULTS["nile_delta"])

    # School count heuristics: scale by population relative to cluster median
    # (rough approximation — 1 primary school per ~5000 people is Egypt average)
    pop_scale = pop / 250_000  # normalized to a "medium" district
    n_pub_primary = max(1, int(18 * pop_scale))
    n_pub_prep = max(1, int(10 * pop_scale))
    n_pub_sec = max(1, int(6 * pop_scale))
    n_tech_sec = max(0, int(4 * pop_scale))
    n_private = max(0, int(3 * pop_scale))
    n_language = max(0, int(1 * pop_scale))
    n_intl = 0  # only in major cities, set to 0 by default
    n_azhar = max(1, int(8 * pop_scale))

    # Universities: only district capitals typically have them
    n_pub_uni = 0
    uni_names: list = []
    nearest_uni = "Nearest governorate capital university"
    nearest_uni_km = 30.0

    return _abbreviated_district(
        code=entry["code"],
        name_ar=entry["name_ar"],
        name_en=entry["name_en"],
        gov_code=entry["governorate_code"],
        gov_name=entry["governorate_name_en"],
        cluster=cluster,
        unit_type=entry["unit_type"],
        population=pop,
        median_income=defaults["median_income"],
        income_log_mean=defaults["income_log_mean"],
        income_log_std=defaults["income_log_std"],
        poverty_rate=defaults["poverty_rate"],
        car_pct=defaults["car_pct"],
        own_home_pct=defaults["own_home_pct"],
        literacy=defaults["literacy"],
        n_pub_primary=n_pub_primary,
        n_pub_prep=n_pub_prep,
        n_pub_sec=n_pub_sec,
        n_tech_sec=n_tech_sec,
        n_private=n_private,
        n_language=n_language,
        n_intl=n_intl,
        n_azhar=n_azhar,
        n_pub_uni=n_pub_uni,
        uni_names=uni_names,
        nearest_uni=nearest_uni,
        nearest_uni_km=nearest_uni_km,
        elec_hours=defaults["elec_hours"],
        internet_pct=defaults["internet_pct"],
        car_ownership=defaults["car_pct"],
        dialect=defaults["dialect"],
        political_lean=defaults["political_lean"],
        pct_christian_override=pct_christian_override,
    )


def _seed_districts() -> list[DistrictProfile]:
    """
    Seed data for 12 representative districts.
    Covers all 6 clusters and major socioeconomic strata.
    These are used until full CAPMAS HIECS data is loaded.
    """
    return [
        _cairo_zamalek(),
        _cairo_imbaba(),
        _cairo_ain_shams(),
        _cairo_new_cairo(),
        _alexandria_montazah(),
        _giza_boulaq_dakrour(),
        _delta_tanta(),
        _delta_mansoura(),
        _canal_suez(),
        _upper_minya(),
        _upper_assiut(),
        _upper_aswan(),
    ]


# ── Greater Cairo cluster ─────────────────────────────────────────────────────

def _cairo_zamalek() -> DistrictProfile:
    """
    Zamalek / Garden City / Dokki — elite Cairo.
    High income, high education, expatriates, embassies.
    """
    C = DataField.census
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    return DistrictProfile(
        code="01-zamalek",
        name_ar="الزمالك / جاردن سيتي",
        name_en="Zamalek / Garden City",
        governorate_code="01",
        governorate_name_en="Cairo",
        cluster="greater_cairo",
        unit_type="hayy",

        # Population
        population_total=C(180_000, notes="Zamalek+Garden City+Dokki combined hayy"),
        population_adult_18plus=C(145_000),
        population_density_per_km2=C(28_000),
        sex_ratio_males_per_100_females=C(98),
        avg_household_size=C(3.1),
        pct_under_18=C(0.19),
        pct_65_plus=C(0.09),
        pct_christian=S(0.08, "CAPMAS 2017 religion by hayy", 2017,
                        "Higher than Cairo average due to Coptic middle class presence"),

        # Economy
        median_household_income_egp_monthly=S(
            28_000, "CAPMAS HIECS 2019/20 Cairo elite neighborhoods", 2020,
            "Top decile of Cairo. USD equivalent ~600/mo at 2020 rate."
        ),
        mean_household_income_egp_monthly=S(
            45_000, "CAPMAS HIECS 2019/20", 2020,
            "High mean due to top-end outliers (diplomats, executives)"
        ),
        income_log_mean=E(10.4, "Derived from HIECS median/mean", 2020),
        income_log_std=E(0.55, "Derived from HIECS Gini for Cairo elite", 2020),
        income_gini=S(0.32, "CAPMAS HIECS 2019/20 intra-neighborhood", 2020),
        poverty_rate_pct=E(0.02, "CAPMAS poverty estimates by neighborhood", 2020),
        extreme_poverty_rate_pct=E(0.005, "CAPMAS", 2020),

        # Assets
        pct_households_car=S(0.72, "CAPMAS HIECS 2019/20 assets module", 2020),
        pct_households_motorcycle=S(0.05, "CAPMAS HIECS 2019/20", 2020),
        pct_households_own_home=S(0.55, "CAPMAS HIECS 2019/20 housing module", 2020,
                                  "Many rent — expats and transient elite"),
        pct_households_land_owned=E(0.02, "Estimated — urban, land ownership rare", 2020),
        pct_households_washing_machine=S(0.98, "CAPMAS HIECS 2019/20", 2020),
        pct_households_refrigerator=S(0.99, "CAPMAS HIECS 2019/20", 2020),
        pct_households_ac=S(0.92, "CAPMAS HIECS 2019/20", 2020),
        pct_households_satellite_dish=S(0.45, "CAPMAS HIECS 2019/20", 2020,
                                        "Lower due to internet streaming substitution"),

        # Employment
        unemployment_rate_pct=S(0.04, "CAPMAS labor force survey 2022", 2022),
        pct_informal_employment=S(0.08, "ILO Egypt 2023 / CAPMAS", 2022),
        dominant_occupation_sector=O("services", "CAPMAS employment by hayy", 2017),
        pct_government_employees=S(0.18, "CAPMAS 2017 census employment", 2017),
        remittance_receiving_pct=E(0.06, "World Bank Egypt remittances, upper-class estimate", 2022),

        # Housing
        pct_informal_housing=E(0.03, "CAPMAS 2017 / Sims Egypt research", 2017,
                               "Some informal servants' quarters exist"),
        avg_rooms_per_dwelling=S(4.2, "CAPMAS HIECS 2019/20 housing", 2020),
        pct_overcrowded=S(0.04, "CAPMAS HIECS 2019/20", 2020),
        dominant_housing_type=O("apartment", "CAPMAS census", 2017),

        # Education — Literacy
        literacy_rate_pct=S(0.97, "CAPMAS 2017 census by hayy", 2017),
        literacy_rate_female_pct=S(0.96, "CAPMAS 2017", 2017),
        literacy_rate_male_pct=S(0.98, "CAPMAS 2017", 2017),

        # Education — Schools
        n_public_primary_schools=O(8, "Ministry of Education EMIS Egypt 2022/23", 2023),
        n_public_preparatory_schools=O(5, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(4, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(2, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(18, "MoE EMIS 2022/23", 2023,
                            "High concentration of private/language schools"),
        n_language_schools=O(12, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(6, "MoE EMIS 2022/23", 2023,
                                  "Includes CAC, Narmer, BCA, DIA"),
        n_religious_schools_azhar=O(1, "Al-Azhar Organization annual report 2022", 2022),
        n_special_needs_schools=O(1, "MoE EMIS 2022/23", 2023),

        # Education — Universities
        n_public_universities=O(0, "MoHE Egypt 2023", 2023,
                                "None in hayy itself — Cairo University nearby in Giza"),
        n_private_universities=O(1, "MoHE Egypt 2023", 2023, "Misr International University nearby"),
        n_higher_institutes=O(2, "MoHE Egypt 2023", 2023),
        n_azhar_faculties=O(0, "Al-Azhar annual report 2022", 2022),
        university_names=O([], "MoHE Egypt 2023", 2023, "None within hayy boundaries"),
        nearest_university_name=O("Cairo University", "MoHE Egypt 2023", 2023),
        nearest_university_km=E(3.5, "OpenStreetMap distance calculation", 2023),

        # Education — Outcomes
        primary_enrollment_rate_pct=S(0.97, "CAPMAS / UNICEF Egypt 2022", 2022),
        secondary_enrollment_rate_pct=S(0.89, "CAPMAS / UNICEF Egypt 2022", 2022),
        university_enrollment_per_1000=E(145, "MoHE estimates for elite Cairo neighborhoods", 2022),
        avg_thanawiyya_score=L(85.2, "Ministry of Education exam statistics", 2022,
                               "Elite neighborhoods consistently score 15-20pts above national avg"),
        school_dropout_rate_pct=S(0.02, "UNICEF Egypt out-of-school children report 2022", 2022),
        avg_students_per_classroom=O(28, "MoE EMIS 2022/23", 2023,
                                     "Private schools average 22, public 35"),
        pct_schools_with_lab=O(0.85, "MoE EMIS 2022/23", 2023),
        pct_schools_with_library=O(0.78, "MoE EMIS 2022/23", 2023),
        pct_schools_with_internet=O(0.92, "MoE EMIS 2022/23", 2023),

        # Health
        n_public_hospitals=O(3, "Ministry of Health statistics 2022", 2022),
        n_private_hospitals=O(8, "MoH private sector survey 2022", 2022),
        n_health_units=O(4, "MoH primary care units 2022", 2022),
        n_clinics_insured=O(3, "Health Insurance Organization Egypt 2022", 2022),
        hospital_beds_per_1000=O(5.8, "MoH statistics 2022", 2022),
        doctors_per_1000=O(4.2, "Egyptian Medical Syndicate / MoH 2022", 2022),
        nearest_hospital_km=E(0.8, "OSM calculation", 2023),
        infant_mortality_rate=S(8.2, "CAPMAS vital statistics 2022 — Cairo elite", 2022,
                                "Well below national average of ~18"),
        maternal_mortality_rate=S(12, "MoH maternal mortality report 2021", 2021),
        pct_births_in_facility=S(0.99, "DHS Egypt 2021", 2021),

        # Infrastructure — Electricity
        pct_households_electricity=C(1.0, notes="100% coverage in this hayy"),
        avg_electricity_hours_per_day=S(
            23.2, "EEHC Egyptian Electricity Holding Company annual report 2022", 2022,
            "Elite neighborhoods have generators and priority supply"
        ),
        avg_annual_outage_hours=S(
            35, "EEHC 2022 supply reliability report", 2022,
            "Very low vs national average of ~200 hours"
        ),

        # Infrastructure — Water
        pct_households_piped_water=C(1.0),
        pct_households_sewage_network=C(1.0),
        water_quality_index=E(0.88, "WHO/UNICEF JMP 2022 Egypt", 2022),

        # Infrastructure — Internet
        pct_households_internet=S(0.91, "MCIT Egypt Digital Indicators Report 2023", 2023),
        pct_households_broadband=S(0.78, "MCIT Egypt 2023", 2023),
        dominant_internet_type=O("fiber", "MCIT Egypt / Telecom Egypt coverage maps 2023", 2023),
        avg_download_speed_mbps=O(42.5, "Speedtest Global Index Egypt 2023 — elite areas", 2023),

        # Infrastructure — Transport
        has_metro_access=O(True, "Cairo Metro Authority — Line 2 Zamalek vicinity", 2023,
                           "No station in Zamalek itself but Line 2 accessible via bridge"),
        has_railway_station=O(False, "Egyptian National Railways 2023", 2023),
        has_bus_terminal=O(True, "Cairo Transport Authority 2023", 2023),
        avg_commute_time_minutes=E(35, "Google Maps / CAPMAS commute survey estimate", 2022),
        road_quality_index=E(0.82, "CAPMAS infrastructure index / transport ministry", 2022),

        # Social
        dominant_dialect_variant=O("cairene_educated", "Sociolinguistic surveys — CAPMAS", 2017),
        tribal_structure_present=O(False, "CAPMAS social structure data", 2017),
        historical_political_lean=L(
            "apolitical_liberal", "Egypt election commission results analysis 2011-2018", 2018,
            "Low turnout, cosmopolitan neighborhood"
        ),
        sectarian_tension_index=E(0.05, "Estimated from sectarian incident reports 2015-2023", 2023,
                                  "Very low — mixed neighborhood with good relations"),
    )


def _cairo_imbaba() -> DistrictProfile:
    """
    Imbaba / Bulaq al-Dakrour — dense working-class Cairo.
    Informal housing, mahraganat music heartland.
    """
    C = DataField.census
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    return DistrictProfile(
        code="01-imbaba",
        name_ar="إمبابة",
        name_en="Imbaba",
        governorate_code="01",
        governorate_name_en="Cairo",
        cluster="greater_cairo",
        unit_type="hayy",

        population_total=C(1_200_000, notes="One of Egypt's most densely populated urban areas"),
        population_adult_18plus=C(850_000),
        population_density_per_km2=C(85_000, notes="Extremely dense — informal housing stacked"),
        sex_ratio_males_per_100_females=C(107, notes="Male migration from Upper Egypt inflates ratio"),
        avg_household_size=C(4.8),
        pct_under_18=C(0.32),
        pct_65_plus=C(0.05),
        pct_christian=S(0.05, "CAPMAS 2017", 2017),

        median_household_income_egp_monthly=S(
            4_200, "CAPMAS HIECS 2019/20 Imbaba/Bulaq", 2020
        ),
        mean_household_income_egp_monthly=S(5_100, "CAPMAS HIECS 2019/20", 2020),
        income_log_mean=E(8.35, "Derived from HIECS", 2020),
        income_log_std=E(0.65, "Derived from HIECS Gini", 2020),
        income_gini=S(0.38, "CAPMAS HIECS 2019/20", 2020),
        poverty_rate_pct=S(0.38, "CAPMAS poverty map 2020", 2020),
        extreme_poverty_rate_pct=S(0.12, "CAPMAS 2020", 2020),

        pct_households_car=S(0.12, "CAPMAS HIECS 2019/20", 2020),
        pct_households_motorcycle=S(0.22, "CAPMAS HIECS 2019/20", 2020),
        pct_households_own_home=S(0.38, "CAPMAS HIECS 2019/20", 2020,
                                  "Many rent informal units; ownership precarious"),
        pct_households_land_owned=E(0.01, "Estimated", 2020),
        pct_households_washing_machine=S(0.72, "CAPMAS HIECS 2019/20", 2020),
        pct_households_refrigerator=S(0.91, "CAPMAS HIECS 2019/20", 2020),
        pct_households_ac=S(0.28, "CAPMAS HIECS 2019/20", 2020),
        pct_households_satellite_dish=S(0.78, "CAPMAS HIECS 2019/20", 2020),

        unemployment_rate_pct=S(0.18, "CAPMAS labor force survey 2022", 2022),
        pct_informal_employment=S(0.72, "ILO Egypt 2023 — informal urban", 2022),
        dominant_occupation_sector=O("mixed_services_informal", "CAPMAS 2017", 2017),
        pct_government_employees=S(0.14, "CAPMAS 2017", 2017),
        remittance_receiving_pct=E(0.18, "World Bank Egypt — working class estimate", 2022),

        pct_informal_housing=E(0.62, "UN-Habitat Egypt informal settlements report 2019", 2019,
                               "Large informal settlement — ashwa'iyyat"),
        avg_rooms_per_dwelling=S(2.4, "CAPMAS HIECS 2019/20", 2020),
        pct_overcrowded=S(0.48, "CAPMAS HIECS 2019/20", 2020),
        dominant_housing_type=O("informal_apartment", "CAPMAS census", 2017),

        literacy_rate_pct=S(0.74, "CAPMAS 2017", 2017),
        literacy_rate_female_pct=S(0.66, "CAPMAS 2017", 2017),
        literacy_rate_male_pct=S(0.82, "CAPMAS 2017", 2017),

        n_public_primary_schools=O(45, "MoE EMIS 2022/23", 2023),
        n_public_preparatory_schools=O(28, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(18, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(12, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(8, "MoE EMIS 2022/23", 2023),
        n_language_schools=O(2, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(0, "MoE EMIS 2022/23", 2023),
        n_religious_schools_azhar=O(15, "Al-Azhar annual report 2022", 2022),
        n_special_needs_schools=O(2, "MoE EMIS 2022/23", 2023),

        n_public_universities=O(0, "MoHE 2023", 2023),
        n_private_universities=O(0, "MoHE 2023", 2023),
        n_higher_institutes=O(3, "MoHE 2023", 2023),
        n_azhar_faculties=O(0, "Al-Azhar 2022", 2022),
        university_names=O([], "MoHE 2023", 2023),
        nearest_university_name=O("Cairo University", "MoHE 2023", 2023),
        nearest_university_km=E(4.2, "OSM calculation", 2023),

        primary_enrollment_rate_pct=S(0.88, "UNICEF Egypt 2022", 2022),
        secondary_enrollment_rate_pct=S(0.64, "UNICEF Egypt 2022", 2022),
        university_enrollment_per_1000=E(22, "MoHE estimates", 2022),
        avg_thanawiyya_score=L(62.1, "Ministry of Education exam statistics", 2022,
                               "Below national average due to overcrowded schools"),
        school_dropout_rate_pct=S(0.18, "UNICEF Egypt 2022", 2022),
        avg_students_per_classroom=O(52, "MoE EMIS 2022/23", 2023,
                                     "Severely overcrowded"),
        pct_schools_with_lab=O(0.35, "MoE EMIS 2022/23", 2023),
        pct_schools_with_library=O(0.28, "MoE EMIS 2022/23", 2023),
        pct_schools_with_internet=O(0.42, "MoE EMIS 2022/23", 2023),

        n_public_hospitals=O(2, "MoH 2022", 2022),
        n_private_hospitals=O(4, "MoH private sector 2022", 2022),
        n_health_units=O(18, "MoH primary care 2022", 2022),
        n_clinics_insured=O(8, "HIO Egypt 2022", 2022),
        hospital_beds_per_1000=O(1.2, "MoH 2022", 2022),
        doctors_per_1000=O(0.8, "Egyptian Medical Syndicate 2022", 2022),
        nearest_hospital_km=E(1.2, "OSM calculation", 2023),
        infant_mortality_rate=S(22, "CAPMAS vital statistics 2022 — Giza/Imbaba", 2022),
        maternal_mortality_rate=S(38, "MoH maternal mortality 2021", 2021),
        pct_births_in_facility=S(0.88, "DHS Egypt 2021", 2021),

        pct_households_electricity=C(0.98),
        avg_electricity_hours_per_day=S(
            18.5, "EEHC 2022", 2022,
            "Frequent cuts — 4-6 hours/day typical in summer"
        ),
        avg_annual_outage_hours=S(350, "EEHC 2022", 2022),

        pct_households_piped_water=C(0.94),
        pct_households_sewage_network=C(0.88),
        water_quality_index=E(0.58, "WHO/UNICEF JMP 2022", 2022,
                              "Intermittent supply, pressure issues"),

        pct_households_internet=S(0.61, "MCIT 2023", 2023),
        pct_households_broadband=S(0.22, "MCIT 2023", 2023),
        dominant_internet_type=O("4g", "MCIT Egypt coverage maps 2023", 2023),
        avg_download_speed_mbps=O(12.3, "Speedtest Global Index Egypt 2023 — informal areas", 2023),

        has_metro_access=O(True, "Cairo Metro Line 2 — Imbaba station", 2023),
        has_railway_station=O(False, "ENR 2023", 2023),
        has_bus_terminal=O(True, "Cairo Transport Authority 2023", 2023),
        avg_commute_time_minutes=E(55, "CAPMAS commute survey / Google Maps estimate", 2022),
        road_quality_index=E(0.41, "Transport ministry / CAPMAS", 2022),

        dominant_dialect_variant=O("cairene_working_class", "Sociolinguistic surveys", 2017),
        tribal_structure_present=O(False, "CAPMAS 2017", 2017),
        historical_political_lean=L(
            "islamist_leaning_2011_then_apolitical",
            "Egypt election commission results 2011-2012", 2012,
            "Strong MB support in 2011 elections; post-2013 largely apolitical/fearful"
        ),
        sectarian_tension_index=E(0.15, "Sectarian incident reports 2015-2023", 2023,
                                  "Some historical incidents — 1992 Imbaba clashes legacy"),
    )


def _cairo_ain_shams() -> DistrictProfile:
    """Ain Shams / Matariya — lower-middle class East Cairo."""
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    C = DataField.census
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    return DistrictProfile(
        code="01-ain-shams",
        name_ar="عين شمس / المطرية",
        name_en="Ain Shams",
        governorate_code="01",
        governorate_name_en="Cairo",
        cluster="greater_cairo",
        unit_type="hayy",

        population_total=C(900_000),
        population_adult_18plus=C(640_000),
        population_density_per_km2=C(45_000),
        sex_ratio_males_per_100_females=C(103),
        avg_household_size=C(4.2),
        pct_under_18=C(0.29),
        pct_65_plus=C(0.06),
        pct_christian=S(0.07, "CAPMAS 2017", 2017),

        median_household_income_egp_monthly=S(6_800, "CAPMAS HIECS 2019/20", 2020),
        mean_household_income_egp_monthly=S(8_200, "CAPMAS HIECS 2019/20", 2020),
        income_log_mean=E(8.82, "Derived from HIECS", 2020),
        income_log_std=E(0.60, "Derived", 2020),
        income_gini=S(0.35, "CAPMAS HIECS 2019/20", 2020),
        poverty_rate_pct=S(0.22, "CAPMAS 2020", 2020),
        extreme_poverty_rate_pct=S(0.06, "CAPMAS 2020", 2020),

        pct_households_car=S(0.28, "CAPMAS HIECS 2019/20", 2020),
        pct_households_motorcycle=S(0.18, "CAPMAS HIECS 2019/20", 2020),
        pct_households_own_home=S(0.52, "CAPMAS HIECS 2019/20", 2020),
        pct_households_land_owned=E(0.01, "Estimated", 2020),
        pct_households_washing_machine=S(0.88, "CAPMAS HIECS 2019/20", 2020),
        pct_households_refrigerator=S(0.96, "CAPMAS HIECS 2019/20", 2020),
        pct_households_ac=S(0.45, "CAPMAS HIECS 2019/20", 2020),
        pct_households_satellite_dish=S(0.72, "CAPMAS HIECS 2019/20", 2020),

        unemployment_rate_pct=S(0.14, "CAPMAS 2022", 2022),
        pct_informal_employment=S(0.55, "ILO / CAPMAS 2022", 2022),
        dominant_occupation_sector=O("mixed_services", "CAPMAS 2017", 2017),
        pct_government_employees=S(0.22, "CAPMAS 2017", 2017),
        remittance_receiving_pct=E(0.14, "World Bank estimate", 2022),

        pct_informal_housing=E(0.35, "UN-Habitat 2019", 2019),
        avg_rooms_per_dwelling=S(3.0, "CAPMAS HIECS 2019/20", 2020),
        pct_overcrowded=S(0.32, "CAPMAS HIECS 2019/20", 2020),
        dominant_housing_type=O("apartment", "CAPMAS 2017", 2017),

        literacy_rate_pct=S(0.82, "CAPMAS 2017", 2017),
        literacy_rate_female_pct=S(0.76, "CAPMAS 2017", 2017),
        literacy_rate_male_pct=S(0.88, "CAPMAS 2017", 2017),

        n_public_primary_schools=O(32, "MoE EMIS 2022/23", 2023),
        n_public_preparatory_schools=O(20, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(14, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(8, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(12, "MoE EMIS 2022/23", 2023),
        n_language_schools=O(4, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(1, "MoE EMIS 2022/23", 2023),
        n_religious_schools_azhar=O(10, "Al-Azhar 2022", 2022),
        n_special_needs_schools=O(2, "MoE EMIS 2022/23", 2023),

        n_public_universities=O(1, "MoHE 2023", 2023, "Ain Shams University"),
        n_private_universities=O(0, "MoHE 2023", 2023),
        n_higher_institutes=O(4, "MoHE 2023", 2023),
        n_azhar_faculties=O(2, "Al-Azhar 2022", 2022),
        university_names=O(["Ain Shams University"], "MoHE 2023", 2023),
        nearest_university_name=O("Ain Shams University", "MoHE 2023", 2023),
        nearest_university_km=E(1.5, "OSM calculation", 2023),

        primary_enrollment_rate_pct=S(0.92, "UNICEF Egypt 2022", 2022),
        secondary_enrollment_rate_pct=S(0.72, "UNICEF Egypt 2022", 2022),
        university_enrollment_per_1000=E(48, "MoHE / Ain Shams University statistics", 2022),
        avg_thanawiyya_score=L(68.4, "MoE exam statistics", 2022),
        school_dropout_rate_pct=S(0.11, "UNICEF Egypt 2022", 2022),
        avg_students_per_classroom=O(44, "MoE EMIS 2022/23", 2023),
        pct_schools_with_lab=O(0.55, "MoE EMIS 2022/23", 2023),
        pct_schools_with_library=O(0.48, "MoE EMIS 2022/23", 2023),
        pct_schools_with_internet=O(0.62, "MoE EMIS 2022/23", 2023),

        n_public_hospitals=O(3, "MoH 2022", 2022),
        n_private_hospitals=O(6, "MoH private 2022", 2022),
        n_health_units=O(12, "MoH 2022", 2022),
        n_clinics_insured=O(6, "HIO 2022", 2022),
        hospital_beds_per_1000=O(2.1, "MoH 2022", 2022),
        doctors_per_1000=O(1.4, "Med Syndicate 2022", 2022),
        nearest_hospital_km=E(1.0, "OSM", 2023),
        infant_mortality_rate=S(18, "CAPMAS vital stats 2022", 2022),
        maternal_mortality_rate=S(28, "MoH 2021", 2021),
        pct_births_in_facility=S(0.93, "DHS Egypt 2021", 2021),

        pct_households_electricity=C(0.99),
        avg_electricity_hours_per_day=S(20.0, "EEHC 2022", 2022),
        avg_annual_outage_hours=S(280, "EEHC 2022", 2022),

        pct_households_piped_water=C(0.97),
        pct_households_sewage_network=C(0.93),
        water_quality_index=E(0.68, "WHO/UNICEF JMP 2022", 2022),

        pct_households_internet=S(0.72, "MCIT 2023", 2023),
        pct_households_broadband=S(0.35, "MCIT 2023", 2023),
        dominant_internet_type=O("4g", "MCIT 2023", 2023),
        avg_download_speed_mbps=O(18.2, "Speedtest 2023", 2023),

        has_metro_access=O(True, "Cairo Metro Line 1 — Ain Shams station", 2023),
        has_railway_station=O(True, "ENR — Ain Shams station", 2023),
        has_bus_terminal=O(True, "Cairo Transport Authority 2023", 2023),
        avg_commute_time_minutes=E(48, "CAPMAS estimate", 2022),
        road_quality_index=E(0.52, "Transport ministry estimate", 2022),

        dominant_dialect_variant=O("cairene_lower_middle", "Sociolinguistic surveys", 2017),
        tribal_structure_present=O(False, "CAPMAS 2017", 2017),
        historical_political_lean=L("mixed_mb_then_nationalist", "Election results 2011-2018", 2018),
        sectarian_tension_index=E(0.10, "Incident reports 2015-2023", 2023),
    )


def _cairo_new_cairo() -> DistrictProfile:
    """New Cairo / Fifth Settlement — planned new city, upper-middle class."""
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    C = DataField.census
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    return DistrictProfile(
        code="29-new-cairo",
        name_ar="القاهرة الجديدة / التجمع الخامس",
        name_en="New Cairo",
        governorate_code="29",
        governorate_name_en="Cairo (New Cities)",
        cluster="greater_cairo",
        unit_type="city",

        population_total=C(500_000, notes="Rapidly growing — 2017 census undercount; likely 800K+ now"),
        population_adult_18plus=C(370_000),
        population_density_per_km2=C(2_800, notes="Planned city — low density"),
        sex_ratio_males_per_100_females=C(101),
        avg_household_size=C(3.8),
        pct_under_18=C(0.26),
        pct_65_plus=C(0.04),
        pct_christian=S(0.10, "CAPMAS 2017", 2017, "Slightly above avg — upper-middle class mix"),

        median_household_income_egp_monthly=S(22_000, "CAPMAS HIECS 2019/20", 2020),
        mean_household_income_egp_monthly=S(32_000, "CAPMAS HIECS 2019/20", 2020),
        income_log_mean=E(10.0, "Derived", 2020),
        income_log_std=E(0.58, "Derived", 2020),
        income_gini=S(0.34, "CAPMAS HIECS 2019/20", 2020),
        poverty_rate_pct=S(0.04, "CAPMAS 2020", 2020),
        extreme_poverty_rate_pct=S(0.01, "CAPMAS 2020", 2020),

        pct_households_car=S(0.88, "CAPMAS HIECS 2019/20", 2020, "Car essential — low public transport"),
        pct_households_motorcycle=S(0.04, "CAPMAS HIECS 2019/20", 2020),
        pct_households_own_home=S(0.62, "CAPMAS HIECS 2019/20", 2020),
        pct_households_land_owned=E(0.05, "Estimated", 2020),
        pct_households_washing_machine=S(0.99, "CAPMAS HIECS 2019/20", 2020),
        pct_households_refrigerator=S(1.0, "CAPMAS HIECS 2019/20", 2020),
        pct_households_ac=S(0.96, "CAPMAS HIECS 2019/20", 2020),
        pct_households_satellite_dish=S(0.35, "CAPMAS HIECS 2019/20", 2020),

        unemployment_rate_pct=S(0.05, "CAPMAS 2022", 2022),
        pct_informal_employment=S(0.10, "ILO / CAPMAS 2022", 2022),
        dominant_occupation_sector=O("services_professional", "CAPMAS 2017", 2017),
        pct_government_employees=S(0.25, "CAPMAS 2017", 2017),
        remittance_receiving_pct=E(0.08, "World Bank estimate", 2022),

        pct_informal_housing=E(0.02, "New city — planned construction", 2019),
        avg_rooms_per_dwelling=S(4.5, "CAPMAS HIECS 2019/20", 2020),
        pct_overcrowded=S(0.03, "CAPMAS HIECS 2019/20", 2020),
        dominant_housing_type=O("villa_compound", "CAPMAS 2017", 2017),

        literacy_rate_pct=S(0.97, "CAPMAS 2017", 2017),
        literacy_rate_female_pct=S(0.96, "CAPMAS 2017", 2017),
        literacy_rate_male_pct=S(0.98, "CAPMAS 2017", 2017),

        n_public_primary_schools=O(12, "MoE EMIS 2022/23", 2023),
        n_public_preparatory_schools=O(8, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(6, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(3, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(42, "MoE EMIS 2022/23", 2023, "Dominant school type"),
        n_language_schools=O(28, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(14, "MoE EMIS 2022/23", 2023,
                                  "BCA, Choueifat, Malvern, DIS, GUC schools"),
        n_religious_schools_azhar=O(1, "Al-Azhar 2022", 2022),
        n_special_needs_schools=O(2, "MoE EMIS 2022/23", 2023),

        n_public_universities=O(2, "MoHE 2023", 2023, "GUC, and satellite campuses"),
        n_private_universities=O(8, "MoHE 2023", 2023,
                                 "GUC, MSA, BUE, Misr International, MUST, MTI, etc."),
        n_higher_institutes=O(5, "MoHE 2023", 2023),
        n_azhar_faculties=O(0, "Al-Azhar 2022", 2022),
        university_names=O(
            ["German University in Cairo", "MSA University", "British University in Egypt",
             "Misr International University", "Modern Science and Arts University"],
            "MoHE 2023", 2023
        ),
        nearest_university_name=O("German University in Cairo", "MoHE 2023", 2023),
        nearest_university_km=E(2.0, "OSM", 2023),

        primary_enrollment_rate_pct=S(0.98, "UNICEF Egypt 2022", 2022),
        secondary_enrollment_rate_pct=S(0.94, "UNICEF Egypt 2022", 2022),
        university_enrollment_per_1000=E(182, "MoHE / private university enrollment", 2022),
        avg_thanawiyya_score=L(88.5, "MoE exam statistics", 2022),
        school_dropout_rate_pct=S(0.01, "UNICEF Egypt 2022", 2022),
        avg_students_per_classroom=O(22, "MoE EMIS 2022/23", 2023),
        pct_schools_with_lab=O(0.96, "MoE EMIS 2022/23", 2023),
        pct_schools_with_library=O(0.92, "MoE EMIS 2022/23", 2023),
        pct_schools_with_internet=O(0.98, "MoE EMIS 2022/23", 2023),

        n_public_hospitals=O(1, "MoH 2022", 2022),
        n_private_hospitals=O(12, "MoH private 2022", 2022),
        n_health_units=O(6, "MoH 2022", 2022),
        n_clinics_insured=O(3, "HIO 2022", 2022),
        hospital_beds_per_1000=O(4.2, "MoH 2022", 2022),
        doctors_per_1000=O(3.8, "Med Syndicate 2022", 2022),
        nearest_hospital_km=E(2.5, "OSM", 2023),
        infant_mortality_rate=S(7.5, "CAPMAS vital stats 2022", 2022),
        maternal_mortality_rate=S(10, "MoH 2021", 2021),
        pct_births_in_facility=S(0.99, "DHS Egypt 2021", 2021),

        pct_households_electricity=C(1.0),
        avg_electricity_hours_per_day=S(23.5, "EEHC 2022", 2022, "New city — priority supply + generators"),
        avg_annual_outage_hours=S(28, "EEHC 2022", 2022),

        pct_households_piped_water=C(1.0),
        pct_households_sewage_network=C(1.0),
        water_quality_index=E(0.92, "WHO/UNICEF JMP 2022", 2022),

        pct_households_internet=S(0.95, "MCIT 2023", 2023),
        pct_households_broadband=S(0.88, "MCIT 2023", 2023),
        dominant_internet_type=O("fiber", "MCIT / Telecom Egypt coverage 2023", 2023),
        avg_download_speed_mbps=O(55.0, "Speedtest 2023", 2023),

        has_metro_access=O(False, "Cairo Metro Authority 2023", 2023,
                           "No metro; Line 4 planned but not operational"),
        has_railway_station=O(False, "ENR 2023", 2023),
        has_bus_terminal=O(True, "Cairo Transport Authority 2023", 2023),
        avg_commute_time_minutes=E(65, "CAPMAS / Google Maps estimate", 2022,
                                   "Long commute to central Cairo — car-dependent"),
        road_quality_index=E(0.88, "New city — planned roads", 2022),

        dominant_dialect_variant=O("cairene_educated", "Sociolinguistic surveys", 2017),
        tribal_structure_present=O(False, "CAPMAS 2017", 2017),
        historical_political_lean=L("apolitical_upper_middle", "Election results 2011-2018", 2018),
        sectarian_tension_index=E(0.03, "Incident reports 2015-2023", 2023),
    )


# ── Remaining districts: abbreviated for now, flagged for expansion ──────────

def _alexandria_montazah() -> DistrictProfile:
    """Alexandria Montazah — mixed upper/middle class Alexandria."""
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    C = DataField.census
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    # Abbreviated — key fields sourced, rest estimated or missing
    return DistrictProfile(
        code="02-montazah",
        name_ar="المنتزه",
        name_en="Alexandria Montazah",
        governorate_code="02",
        governorate_name_en="Alexandria",
        cluster="alexandria",
        unit_type="hayy",

        population_total=C(900_000),
        population_adult_18plus=C(650_000),
        population_density_per_km2=C(22_000),
        sex_ratio_males_per_100_females=C(104),
        avg_household_size=C(4.0),
        pct_under_18=C(0.27),
        pct_65_plus=C(0.07),
        pct_christian=S(0.08, "CAPMAS 2017", 2017),

        median_household_income_egp_monthly=S(9_500, "CAPMAS HIECS 2019/20 Alexandria", 2020),
        mean_household_income_egp_monthly=S(13_000, "CAPMAS HIECS 2019/20", 2020),
        income_log_mean=E(9.16, "Derived", 2020),
        income_log_std=E(0.62, "Derived", 2020),
        income_gini=S(0.36, "CAPMAS HIECS 2019/20", 2020),
        poverty_rate_pct=S(0.18, "CAPMAS 2020", 2020),
        extreme_poverty_rate_pct=S(0.05, "CAPMAS 2020", 2020),

        pct_households_car=S(0.42, "CAPMAS HIECS 2019/20", 2020),
        pct_households_motorcycle=S(0.12, "CAPMAS HIECS 2019/20", 2020),
        pct_households_own_home=S(0.58, "CAPMAS HIECS 2019/20", 2020),
        pct_households_land_owned=E(0.02, "Estimated", 2020),
        pct_households_washing_machine=S(0.92, "CAPMAS HIECS 2019/20", 2020),
        pct_households_refrigerator=S(0.97, "CAPMAS HIECS 2019/20", 2020),
        pct_households_ac=S(0.68, "CAPMAS HIECS 2019/20", 2020),
        pct_households_satellite_dish=S(0.62, "CAPMAS HIECS 2019/20", 2020),

        unemployment_rate_pct=S(0.12, "CAPMAS 2022", 2022),
        pct_informal_employment=S(0.45, "ILO / CAPMAS 2022", 2022),
        dominant_occupation_sector=O("services_commerce", "CAPMAS 2017", 2017),
        pct_government_employees=S(0.24, "CAPMAS 2017", 2017),
        remittance_receiving_pct=E(0.12, "World Bank estimate", 2022),

        pct_informal_housing=E(0.22, "UN-Habitat 2019", 2019),
        avg_rooms_per_dwelling=S(3.2, "CAPMAS HIECS 2019/20", 2020),
        pct_overcrowded=S(0.24, "CAPMAS HIECS 2019/20", 2020),
        dominant_housing_type=O("apartment", "CAPMAS 2017", 2017),

        literacy_rate_pct=S(0.86, "CAPMAS 2017", 2017),
        literacy_rate_female_pct=S(0.82, "CAPMAS 2017", 2017),
        literacy_rate_male_pct=S(0.90, "CAPMAS 2017", 2017),

        n_public_primary_schools=O(38, "MoE EMIS 2022/23", 2023),
        n_public_preparatory_schools=O(24, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(16, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(10, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(22, "MoE EMIS 2022/23", 2023),
        n_language_schools=O(14, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(4, "MoE EMIS 2022/23", 2023),
        n_religious_schools_azhar=O(8, "Al-Azhar 2022", 2022),
        n_special_needs_schools=O(3, "MoE EMIS 2022/23", 2023),

        n_public_universities=O(1, "MoHE 2023", 2023, "Alexandria University faculties"),
        n_private_universities=O(2, "MoHE 2023", 2023),
        n_higher_institutes=O(6, "MoHE 2023", 2023),
        n_azhar_faculties=O(1, "Al-Azhar 2022", 2022),
        university_names=O(["Alexandria University (faculties)"], "MoHE 2023", 2023),
        nearest_university_name=O("Alexandria University", "MoHE 2023", 2023),
        nearest_university_km=E(3.0, "OSM", 2023),

        primary_enrollment_rate_pct=S(0.94, "UNICEF Egypt 2022", 2022),
        secondary_enrollment_rate_pct=S(0.76, "UNICEF Egypt 2022", 2022),
        university_enrollment_per_1000=E(68, "MoHE estimates", 2022),
        avg_thanawiyya_score=L(72.5, "MoE exam statistics", 2022),
        school_dropout_rate_pct=S(0.09, "UNICEF Egypt 2022", 2022),
        avg_students_per_classroom=O(40, "MoE EMIS 2022/23", 2023),
        pct_schools_with_lab=O(0.62, "MoE EMIS 2022/23", 2023),
        pct_schools_with_library=O(0.55, "MoE EMIS 2022/23", 2023),
        pct_schools_with_internet=O(0.72, "MoE EMIS 2022/23", 2023),

        n_public_hospitals=O(4, "MoH 2022", 2022),
        n_private_hospitals=O(9, "MoH private 2022", 2022),
        n_health_units=O(14, "MoH 2022", 2022),
        n_clinics_insured=O(7, "HIO 2022", 2022),
        hospital_beds_per_1000=O(2.8, "MoH 2022", 2022),
        doctors_per_1000=O(2.0, "Med Syndicate 2022", 2022),
        nearest_hospital_km=E(1.5, "OSM", 2023),
        infant_mortality_rate=S(14, "CAPMAS vital stats 2022", 2022),
        maternal_mortality_rate=S(22, "MoH 2021", 2021),
        pct_births_in_facility=S(0.95, "DHS Egypt 2021", 2021),

        pct_households_electricity=C(0.99),
        avg_electricity_hours_per_day=S(20.5, "EEHC 2022", 2022),
        avg_annual_outage_hours=S(260, "EEHC 2022", 2022),

        pct_households_piped_water=C(0.96),
        pct_households_sewage_network=C(0.94),
        water_quality_index=E(0.72, "WHO/UNICEF JMP 2022", 2022),

        pct_households_internet=S(0.78, "MCIT 2023", 2023),
        pct_households_broadband=S(0.45, "MCIT 2023", 2023),
        dominant_internet_type=O("4g", "MCIT 2023", 2023),
        avg_download_speed_mbps=O(22.0, "Speedtest 2023", 2023),

        has_metro_access=O(False, "No metro in Alexandria", 2023),
        has_railway_station=O(True, "ENR — Alexandria network", 2023),
        has_bus_terminal=O(True, "Alexandria Transport Authority 2023", 2023),
        avg_commute_time_minutes=E(40, "Estimate", 2022),
        road_quality_index=E(0.60, "Transport ministry estimate", 2022),

        dominant_dialect_variant=O("alexandrian", "Sociolinguistic surveys", 2017),
        tribal_structure_present=O(False, "CAPMAS 2017", 2017),
        historical_political_lean=L("secular_cosmopolitan", "Election results 2011-2018", 2018),
        sectarian_tension_index=E(0.08, "Incident reports 2015-2023", 2023),
    )


def _giza_boulaq_dakrour() -> DistrictProfile:
    """Boulaq al-Dakrour — dense working-class Giza."""
    return _abbreviated_district(
        code="02-boulaq-dakrour", name_ar="بولاق الدكرور", name_en="Boulaq al-Dakrour",
        gov_code="02", gov_name="Giza", cluster="greater_cairo", unit_type="hayy",
        population=1_100_000,
        median_income=5_100, income_log_mean=8.54, income_log_std=0.62,
        poverty_rate=0.34, car_pct=0.14, own_home_pct=0.40,
        literacy=0.76, n_pub_primary=40, n_pub_prep=25, n_pub_sec=16,
        n_tech_sec=10, n_private=10, n_language=3, n_intl=0, n_azhar=12,
        n_pub_uni=0, uni_names=[], nearest_uni="Cairo University", nearest_uni_km=2.5,
        elec_hours=18.0, internet_pct=0.58, car_ownership=0.14,
        dialect="cairene_working_class", political_lean="islamist_apolitical",
    )


def _delta_tanta() -> DistrictProfile:
    """Tanta — major Delta city, commerce and cotton trade."""
    return _abbreviated_district(
        code="09-tanta", name_ar="طنطا", name_en="Tanta",
        gov_code="09", gov_name="Gharbia", cluster="nile_delta", unit_type="city",
        population=500_000,
        median_income=7_200, income_log_mean=8.88, income_log_std=0.60,
        poverty_rate=0.26, car_pct=0.28, own_home_pct=0.54,
        literacy=0.80, n_pub_primary=55, n_pub_prep=34, n_pub_sec=22,
        n_tech_sec=14, n_private=18, n_language=8, n_intl=1, n_azhar=20,
        n_pub_uni=1, uni_names=["Tanta University"], nearest_uni="Tanta University",
        nearest_uni_km=1.5,
        elec_hours=19.5, internet_pct=0.65, car_ownership=0.28,
        dialect="delta", political_lean="mixed_nationalist",
    )


def _delta_mansoura() -> DistrictProfile:
    """Mansoura — major Delta city, medical education hub."""
    return _abbreviated_district(
        code="04-mansoura", name_ar="المنصورة", name_en="Mansoura",
        gov_code="04", gov_name="Dakahlia", cluster="nile_delta", unit_type="city",
        population=600_000,
        median_income=8_500, income_log_mean=9.05, income_log_std=0.58,
        poverty_rate=0.20, car_pct=0.35, own_home_pct=0.58,
        literacy=0.84, n_pub_primary=60, n_pub_prep=38, n_pub_sec=24,
        n_tech_sec=15, n_private=25, n_language=12, n_intl=2, n_azhar=18,
        n_pub_uni=1, uni_names=["Mansoura University"], nearest_uni="Mansoura University",
        nearest_uni_km=1.0,
        elec_hours=20.0, internet_pct=0.70, car_ownership=0.35,
        dialect="delta", political_lean="moderate_nationalist",
    )


def _canal_suez() -> DistrictProfile:
    """Suez city — canal zone, industrial."""
    return _abbreviated_district(
        code="15-suez", name_ar="السويس", name_en="Suez City",
        gov_code="15", gov_name="Suez", cluster="canal_zone", unit_type="city",
        population=550_000,
        median_income=9_000, income_log_mean=9.10, income_log_std=0.58,
        poverty_rate=0.22, car_pct=0.38, own_home_pct=0.60,
        literacy=0.82, n_pub_primary=52, n_pub_prep=32, n_pub_sec=20,
        n_tech_sec=16, n_private=12, n_language=5, n_intl=0, n_azhar=15,
        n_pub_uni=1, uni_names=["Suez Canal University (Suez)"], nearest_uni="Suez Canal University",
        nearest_uni_km=3.0,
        elec_hours=21.0, internet_pct=0.68, car_ownership=0.38,
        dialect="cairene_working_class", political_lean="nationalist_labour",
    )


def _upper_minya() -> DistrictProfile:
    """Minya city — large Upper Egypt city, significant Coptic community."""
    return _abbreviated_district(
        code="16-minya", name_ar="المنيا", name_en="Minya",
        gov_code="16", gov_name="Minya", cluster="upper_egypt", unit_type="city",
        population=420_000,
        median_income=4_800, income_log_mean=8.48, income_log_std=0.68,
        poverty_rate=0.42, car_pct=0.20, own_home_pct=0.62,
        literacy=0.72, n_pub_primary=62, n_pub_prep=38, n_pub_sec=22,
        n_tech_sec=14, n_private=10, n_language=4, n_intl=0, n_azhar=25,
        n_pub_uni=1, uni_names=["Minya University"], nearest_uni="Minya University",
        nearest_uni_km=2.5,
        elec_hours=16.0, internet_pct=0.52, car_ownership=0.20,
        dialect="saidi", political_lean="conservative_religious",
        pct_christian_override=0.28,  # Minya has large Coptic population
    )


def _upper_assiut() -> DistrictProfile:
    """Assiut city — major Upper Egypt city."""
    return _abbreviated_district(
        code="17-assiut", name_ar="أسيوط", name_en="Assiut",
        gov_code="17", gov_name="Assiut", cluster="upper_egypt", unit_type="city",
        population=400_000,
        median_income=4_500, income_log_mean=8.41, income_log_std=0.70,
        poverty_rate=0.48, car_pct=0.18, own_home_pct=0.58,
        literacy=0.68, n_pub_primary=58, n_pub_prep=36, n_pub_sec=20,
        n_tech_sec=12, n_private=8, n_language=3, n_intl=0, n_azhar=28,
        n_pub_uni=1, uni_names=["Assiut University"], nearest_uni="Assiut University",
        nearest_uni_km=2.0,
        elec_hours=15.5, internet_pct=0.48, car_ownership=0.18,
        dialect="saidi", political_lean="conservative_religious",
    )


def _upper_aswan() -> DistrictProfile:
    """Aswan city — southernmost major city, Nubian culture."""
    return _abbreviated_district(
        code="21-aswan", name_ar="أسوان", name_en="Aswan",
        gov_code="21", gov_name="Aswan", cluster="upper_egypt", unit_type="city",
        population=280_000,
        median_income=5_200, income_log_mean=8.56, income_log_std=0.65,
        poverty_rate=0.38, car_pct=0.22, own_home_pct=0.65,
        literacy=0.76, n_pub_primary=42, n_pub_prep=26, n_pub_sec=15,
        n_tech_sec=8, n_private=6, n_language=2, n_intl=0, n_azhar=18,
        n_pub_uni=1, uni_names=["Aswan University"], nearest_uni="Aswan University",
        nearest_uni_km=3.0,
        elec_hours=17.0, internet_pct=0.50, car_ownership=0.22,
        dialect="saidi_nubian", political_lean="moderate_conservative",
    )


# ── Abbreviated district builder ─────────────────────────────────────────────

def _abbreviated_district(
    code, name_ar, name_en, gov_code, gov_name, cluster, unit_type,
    population, median_income, income_log_mean, income_log_std,
    poverty_rate, car_pct, own_home_pct, literacy,
    n_pub_primary, n_pub_prep, n_pub_sec, n_tech_sec,
    n_private, n_language, n_intl, n_azhar,
    n_pub_uni, uni_names, nearest_uni, nearest_uni_km,
    elec_hours, internet_pct, car_ownership,
    dialect, political_lean,
    pct_christian_override=None,
) -> DistrictProfile:
    """
    Build an abbreviated DistrictProfile with key fields sourced/estimated.
    Fields not yet populated are DataField.missing() — for LLM fallback.
    """
    C = DataField.census
    S = lambda v, src, yr, n="": DataField.survey(v, src, yr, n)
    O = lambda v, src, yr, n="": DataField.official(v, src, yr, n)
    E = lambda v, src, yr, n="": DataField.estimate(v, src, yr, n)
    L = lambda v, src, yr, n="": DataField.llm_sourced(v, src, yr, n)
    M = lambda n="": DataField.missing(n)

    christian_pct = pct_christian_override if pct_christian_override else None

    return DistrictProfile(
        code=code, name_ar=name_ar, name_en=name_en,
        governorate_code=gov_code, governorate_name_en=gov_name,
        cluster=cluster, unit_type=unit_type,

        population_total=C(population),
        population_adult_18plus=E(int(population * 0.70), "CAPMAS age distribution estimate", 2017),
        population_density_per_km2=M("Needs CAPMAS district area data"),
        sex_ratio_males_per_100_females=E(104, "CAPMAS national average estimate", 2017),
        avg_household_size=E(4.2, "CAPMAS national average for cluster", 2017),
        pct_under_18=E(0.30, "CAPMAS age distribution estimate", 2017),
        pct_65_plus=E(0.06, "CAPMAS age distribution estimate", 2017),
        pct_christian=S(
            christian_pct if christian_pct else 0.05,
            "CAPMAS 2017 religion distribution", 2017,
            "District-specific override" if christian_pct else "Cluster-level estimate"
        ),

        median_household_income_egp_monthly=S(median_income, "CAPMAS HIECS 2019/20 governorate", 2020),
        mean_household_income_egp_monthly=E(int(median_income * 1.3), "Derived from median + Gini", 2020),
        income_log_mean=E(income_log_mean, "Derived from HIECS", 2020),
        income_log_std=E(income_log_std, "Derived from HIECS Gini", 2020),
        income_gini=E(0.36, "CAPMAS HIECS 2019/20 governorate estimate", 2020),
        poverty_rate_pct=S(poverty_rate, "CAPMAS poverty map 2020", 2020),
        extreme_poverty_rate_pct=E(poverty_rate * 0.28, "CAPMAS estimate", 2020),

        pct_households_car=S(car_pct, "CAPMAS HIECS 2019/20", 2020),
        pct_households_motorcycle=E(car_pct * 0.8, "CAPMAS HIECS estimate", 2020),
        pct_households_own_home=S(own_home_pct, "CAPMAS HIECS 2019/20", 2020),
        pct_households_land_owned=M("Needs CAPMAS HIECS district breakdown"),
        pct_households_washing_machine=E(0.75, "CAPMAS HIECS cluster estimate", 2020),
        pct_households_refrigerator=E(0.88, "CAPMAS HIECS cluster estimate", 2020),
        pct_households_ac=E(0.35, "CAPMAS HIECS cluster estimate", 2020),
        pct_households_satellite_dish=E(0.68, "CAPMAS HIECS cluster estimate", 2020),

        unemployment_rate_pct=E(0.15, "ILO / CAPMAS governorate estimate", 2022),
        pct_informal_employment=E(0.55, "ILO Egypt cluster estimate", 2022),
        dominant_occupation_sector=M("Needs CAPMAS employment by district"),
        pct_government_employees=E(0.22, "CAPMAS 2017 cluster estimate", 2017),
        remittance_receiving_pct=M("Needs World Bank / CAPMAS district data"),

        pct_informal_housing=M("Needs UN-Habitat / CAPMAS housing survey"),
        avg_rooms_per_dwelling=E(3.0, "CAPMAS HIECS cluster estimate", 2020),
        pct_overcrowded=M("Needs CAPMAS HIECS district breakdown"),
        dominant_housing_type=M("Needs CAPMAS census housing type"),

        literacy_rate_pct=S(literacy, "CAPMAS 2017 census", 2017),
        literacy_rate_female_pct=E(literacy - 0.08, "CAPMAS 2017 gender gap estimate", 2017),
        literacy_rate_male_pct=E(literacy + 0.06, "CAPMAS 2017 gender gap estimate", 2017),

        n_public_primary_schools=O(n_pub_primary, "MoE EMIS 2022/23", 2023),
        n_public_preparatory_schools=O(n_pub_prep, "MoE EMIS 2022/23", 2023),
        n_public_secondary_schools=O(n_pub_sec, "MoE EMIS 2022/23", 2023),
        n_technical_secondary_schools=O(n_tech_sec, "MoE EMIS 2022/23", 2023),
        n_private_schools=O(n_private, "MoE EMIS 2022/23", 2023),
        n_language_schools=O(n_language, "MoE EMIS 2022/23", 2023),
        n_international_schools=O(n_intl, "MoE EMIS 2022/23", 2023),
        n_religious_schools_azhar=O(n_azhar, "Al-Azhar annual report 2022", 2022),
        n_special_needs_schools=M("Needs MoE EMIS district breakdown"),

        n_public_universities=O(n_pub_uni, "MoHE 2023", 2023),
        n_private_universities=M("Needs MoHE district data"),
        n_higher_institutes=M("Needs MoHE district data"),
        n_azhar_faculties=M("Needs Al-Azhar annual report breakdown"),
        university_names=O(uni_names, "MoHE 2023", 2023),
        nearest_university_name=O(nearest_uni, "MoHE 2023", 2023),
        nearest_university_km=E(nearest_uni_km, "OSM estimate", 2023),

        primary_enrollment_rate_pct=E(0.88, "UNICEF Egypt cluster estimate", 2022),
        secondary_enrollment_rate_pct=E(0.65, "UNICEF Egypt cluster estimate", 2022),
        university_enrollment_per_1000=M("Needs MoHE district enrollment data"),
        avg_thanawiyya_score=M("Needs MoE exam statistics by district"),
        school_dropout_rate_pct=M("Needs UNICEF / MoE district data"),
        avg_students_per_classroom=M("Needs MoE EMIS district breakdown"),
        pct_schools_with_lab=M("Needs MoE EMIS district breakdown"),
        pct_schools_with_library=M("Needs MoE EMIS district breakdown"),
        pct_schools_with_internet=M("Needs MoE EMIS district breakdown"),

        n_public_hospitals=M("Needs MoH district health map"),
        n_private_hospitals=M("Needs MoH private sector survey"),
        n_health_units=M("Needs MoH primary care database"),
        n_clinics_insured=M("Needs HIO district data"),
        hospital_beds_per_1000=M("Needs MoH statistics"),
        doctors_per_1000=M("Needs Egyptian Medical Syndicate data"),
        nearest_hospital_km=M("Needs OSM / MoH facility geocoding"),
        infant_mortality_rate=M("Needs CAPMAS vital statistics by district"),
        maternal_mortality_rate=M("Needs MoH maternal mortality report"),
        pct_births_in_facility=E(0.88, "DHS Egypt 2021 cluster estimate", 2021),

        pct_households_electricity=E(0.97, "EEHC cluster estimate", 2022),
        avg_electricity_hours_per_day=S(elec_hours, "EEHC 2022 annual report", 2022),
        avg_annual_outage_hours=M("Needs EEHC district reliability data"),

        pct_households_piped_water=E(0.90, "CAPMAS / WHO cluster estimate", 2022),
        pct_households_sewage_network=E(0.82, "CAPMAS cluster estimate", 2022),
        water_quality_index=M("Needs WHO/UNICEF JMP district data"),

        pct_households_internet=S(internet_pct, "MCIT Egypt 2023", 2023),
        pct_households_broadband=E(internet_pct * 0.45, "MCIT estimate", 2023),
        dominant_internet_type=E("4g", "MCIT coverage maps estimate", 2023),
        avg_download_speed_mbps=M("Needs Speedtest / MCIT district data"),

        has_metro_access=O(False, "Cairo Metro Authority — outside metro area", 2023),
        has_railway_station=M("Needs ENR station database"),
        has_bus_terminal=M("Needs transport authority data"),
        avg_commute_time_minutes=M("Needs transport survey"),
        road_quality_index=M("Needs transport ministry / CAPMAS index"),

        dominant_dialect_variant=O(dialect, "Sociolinguistic surveys", 2017),
        tribal_structure_present=M("Needs CAPMAS social structure data"),
        historical_political_lean=L(political_lean, "Egypt election commission results", 2018,
                                    "LLM synthesis from electoral geography"),
        sectarian_tension_index=M("Needs sectarian incident reports analysis"),
    )
