# SPDX-License-Identifier: CC-BY-4.0
# Copyright (C) 2026 Personae Contributors
"""
RDR — Response Distribution Repository schema.

An RDR entry records the empirically observed distribution of responses to a
specific survey question (or question type) within a specific population segment.
These distributions are used by the ValidationRunner to calibrate simulated
outputs against known ground truth.

Unlike PCR entries (which record demographic → behavioural correlations),
RDR entries record the actual distribution of answers — what % of a group
said "Yes", or the mean ± SD on a Likert scale, or the NPS breakdown.

Licence: CC-BY 4.0 — entries are community-contributed empirical data.
"""
from typing import Optional
from pydantic import BaseModel, Field


class RDRDistribution(BaseModel):
    """
    The observed response distribution for one question in one population.

    Supports three distribution shapes:
    - categorical: {option_label: proportion} — for MC, checkbox, demographic
    - numeric: mean + std_dev — for Likert, rating, NPS, ranking
    - free_text_themes: list of dominant themes — for open_text (not used in calibration)
    """
    # Categorical distribution (proportions must sum to ~1.0)
    proportions: Optional[dict[str, float]] = Field(
        default=None,
        description="Option label → observed proportion, e.g. {'Yes': 0.64, 'No': 0.36}",
    )
    # Numeric distribution
    mean: Optional[float] = None
    std_dev: Optional[float] = None
    median: Optional[float] = None
    # For NPS: net promoter score itself
    nps_score: Optional[float] = None
    # For open text: dominant themes (informational only)
    themes: Optional[list[str]] = None

    n_respondents: int = Field(description="Sample size this distribution is based on")


class RDREntry(BaseModel):
    """
    One RDR entry: an empirical response distribution for a question
    in a defined population.
    """
    # Question identification — matched by type + topic keywords
    question_topic: str = Field(
        description=(
            "The survey topic this entry applies to, as a short phrase. "
            "Used for fuzzy matching against live survey questions. "
            "e.g. 'trust in national government', 'satisfaction with banking services'"
        )
    )
    question_type: str = Field(
        description="Question type this distribution applies to: multiple_choice|likert|nps|etc."
    )
    question_text_example: Optional[str] = Field(
        default=None,
        description="The exact question wording from the source survey, for reference.",
    )

    # Population scope
    population: str = Field(
        description=(
            "Population this distribution was measured in. "
            "e.g. 'Global (27 countries)', 'Nigeria adults 18+', 'US registered voters'"
        )
    )
    country_iso: Optional[str] = Field(
        default=None,
        description="ISO 3166-1 alpha-2 code if country-specific, else None for global.",
    )
    demographic_filter: Optional[dict] = Field(
        default=None,
        description=(
            "Optional demographic constraints, e.g. {'age_band': '18-34', 'gender': 'female'}. "
            "If None, the entry applies to the full stated population."
        ),
    )

    # The distribution
    distribution: RDRDistribution

    # Provenance
    source_name: str = Field(description="Name of the source study/dataset, e.g. 'YouGov Global'")
    source_year: int
    source_url: Optional[str] = None
    source_citation: str

    # Applicability
    applicability_notes: Optional[str] = Field(
        default=None,
        description=(
            "Notes on when this distribution may not generalise, e.g. "
            "'pre-COVID; trust levels may have shifted post-2020'"
        ),
    )
    schema_version: str = "1.0"
