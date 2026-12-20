# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
CensusRepository: serves population demographic distributions by country.

Used by the cohort creation API to auto-populate demographic_dimensions when
a country_context is provided and no explicit dimensions are supplied.

Data source: packages/census/fixtures/demographics.json (schema v2.0)
  Tier 1 — universal:
    age/gender    UN World Population Prospects 2024, 2025 estimates
    residence     World Bank WDI 2023
    education     UNESCO UIS / Barro-Lee 2020 / national statistical offices
    wealth_tier   World Bank Poverty & Inequality Platform / DHS wealth quintile methodology 2020-2023
    employment_status  ILO ILOSTAT 2023 + World Employment & Social Outlook 2023
    marital_status     UN Demographic Yearbook 2022 / DHS Programme country reports
  Tier 2 — contextual:
    religion      Pew Research Center Global Religious Futures 2020
    mobile_access GSMA Mobile Economy 2024 / ITU ICT Development Index 2023
  Tier 3 — structural:
    region        National statistical offices (latest census/population estimates)
    migration_status  World Bank Migration & Remittances 2023 / UNHCR / IOM
    household_size    UN Household Size and Composition 2022 / DHS Programme
"""
import json
import logging
import pathlib
from typing import Optional

logger = logging.getLogger(__name__)

_FIXTURE_PATH = pathlib.Path(__file__).parent / "fixtures" / "demographics.json"


class CensusRepository:
    """
    Provides census-derived demographic dimension definitions for cohort sampling.

    get_dimensions(iso) returns a list of demographic_dimensions dicts in the
    same format the CohortSampler expects — ready to be stored on Cohort and
    passed directly to _sample_attributes().
    """

    def __init__(self, fixture_path: Optional[pathlib.Path] = None):
        self._path = fixture_path or _FIXTURE_PATH
        self._data: Optional[dict] = None

    def _load(self) -> dict:
        if self._data is None:
            try:
                with open(self._path) as f:
                    self._data = json.load(f)
            except Exception as exc:
                logger.error("Could not load census fixture: %s", exc)
                self._data = {"countries": {}}
        return self._data

    def supported_countries(self) -> list[str]:
        """Return ISO codes for all countries with census data."""
        return list(self._load()["countries"].keys())

    def get_dimensions(self, country_iso: str) -> Optional[list[dict]]:
        """
        Return demographic_dimensions list for a country, or None if unknown.

        Each entry is a dict compatible with CohortSampler._sample_attributes():
          {"name": str, "distribution": "categorical", "categories": [...]}
        """
        data = self._load()
        country = data["countries"].get(country_iso.upper())
        if not country:
            logger.warning("No census data for country '%s'", country_iso)
            return None

        dimensions = []
        for dim_name, dim_def in country["dimensions"].items():
            dimensions.append({
                "name": dim_name,
                "distribution": dim_def["distribution"],
                "categories": dim_def["categories"],
            })
        return dimensions

    def get_country_name(self, country_iso: str) -> Optional[str]:
        data = self._load()
        country = data["countries"].get(country_iso.upper())
        return country["name"] if country else None

    def merge_dimensions(
        self,
        census_dimensions: list[dict],
        user_dimensions: list[dict],
    ) -> list[dict]:
        """
        Merge user-supplied dimensions with census defaults.

        User-supplied dimensions take precedence: if the user specifies "age",
        their distribution is used. Any dimension not supplied by the user is
        filled in from census data.

        This lets users override specific dimensions (e.g. targeting only urban
        respondents) while leaving the rest census-accurate.
        """
        user_names = {d["name"] for d in user_dimensions}
        merged = list(user_dimensions)
        for dim in census_dimensions:
            if dim["name"] not in user_names:
                merged.append(dim)
        return merged
