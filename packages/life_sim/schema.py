# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
SegmentLifeProfile schema.

A SegmentLifeProfile represents a detailed simulated life for a typical member
of a demographic segment in a specific country. It is generated once via a
multi-step LLM pipeline and reused across all persona instances in that segment.

Individual personas inherit the segment profile and apply stochastic variation
(±income, different specific employer, different neighbourhood within type, etc.)

Generation is triggered via the life simulation pipeline and the result is stored:
  - As a JSON file in packages/life_sim/profiles/{country_iso}_{segment_key}.json
  - In the DB as a SegmentLifeProfile record

Update frequency: infrequent — typically once per quarter, or when a significant
structural event changes typical lives in the segment (currency crisis, major
policy change, etc.).
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class HousingProfile(BaseModel):
    tenure: str          # renting | owning | living_with_family | informal
    dwelling_type: str   # apartment | house | room | compound | informal_settlement
    neighbourhood_type: str  # upscale | middle_class | working_class | peri_urban | rural
    neighbourhood_example: str  # e.g. "Surulere, Lagos" or "Eastlands, Nairobi"
    monthly_housing_cost_pct_income: float  # e.g. 0.28 means 28% of income
    cohabitants: str     # e.g. "spouse and one child", "alone", "parents and siblings"
    home_ownership_aspiration: bool


class OccupationProfile(BaseModel):
    sector: str          # e.g. "logistics", "retail", "government", "informal_trade"
    role: str            # e.g. "junior accountant", "market trader", "teacher"
    employer_type: str   # formal_large | formal_sme | informal | self_employed | unemployed
    employment_stability: str  # stable | precarious | seasonal | contract
    monthly_net_income_usd: float
    income_variability: str  # fixed | moderate | high  (for informal/seasonal workers)
    commute_method: str  # bus | motorcycle | car_own | car_rideshare | walk | none
    commute_duration_minutes: int
    has_secondary_income: bool
    secondary_income_description: Optional[str] = None


class MonthlyBudget(BaseModel):
    """Line-item monthly budget in USD equivalent and as % of net income."""
    net_income_usd: float
    housing_usd: float
    food_groceries_usd: float
    transport_usd: float
    utilities_usd: float    # electricity, water, gas
    mobile_data_usd: float
    education_usd: float    # school fees, tuition
    healthcare_usd: float
    entertainment_usd: float
    remittances_usd: float  # money sent to family
    debt_repayments_usd: float
    savings_usd: float
    discretionary_usd: float
    financial_stress_level: str  # low | moderate | high | critical
    month_end_balance: str  # usually_positive | break_even | usually_negative


class DailyRoutine(BaseModel):
    wake_time: str       # e.g. "05:30"
    morning_routine: str # brief description
    breakfast_habit: str # skips | home | street_food | cafe
    commute_description: str
    work_hours: str      # e.g. "08:00–17:00"
    lunch_habit: str     # home | packed | street_food | office_canteen | restaurant
    evening_routine: str
    dinner_habit: str    # home_cooked | takeaway | restaurant | varies
    bedtime: str
    weekend_pattern: str # brief description of typical weekend day


class ConsumptionAtlas(BaseModel):
    grocery_channel: str      # supermarket | local_market | both | online
    grocery_frequency: str    # daily | 2-3x_week | weekly | biweekly
    preferred_grocery_stores: list[str]  # e.g. ["Shoprite", "local market in Yaba"]
    brand_orientation: str    # local_preference | international_preference | price_driven
    restaurant_frequency: str # rarely | 1-2x_month | weekly | several_times_week
    restaurant_type: str      # street_food | local_restaurant | fast_food | mid_range | fine_dining
    fashion_approach: str     # second_hand | fast_fashion | quality_over_quantity | branded
    technology_tier: str      # basic_phone | mid_range_smartphone | flagship_smartphone
    financial_services: list[str]  # e.g. ["GTBank", "OPay", "M-Pesa"]
    payment_method: str       # cash_dominant | mixed | mostly_digital
    ecommerce_usage: str      # never | occasionally | regularly | heavy
    ecommerce_platforms: list[str]
    mobility_services: list[str]  # e.g. ["Bolt", "public_bus", "okada"]


class DigitalSocialProfile(BaseModel):
    smartphone_hours_per_day: float
    primary_social_platforms: list[str]  # e.g. ["WhatsApp", "TikTok", "Twitter/X"]
    news_sources: list[str]
    uses_streaming: bool
    streaming_platforms: list[str]
    banking_digital_vs_branch: str  # digital_only | mostly_digital | mostly_branch | branch_only
    whatsapp_groups: str     # description of WhatsApp usage patterns
    community_involvement: str   # religious | neighbourhood | professional | none | multiple
    religious_practice: str  # none | occasional | regular | devout
    civic_engagement: str    # apathetic | occasional_voter | engaged | activist


class HealthWellbeing(BaseModel):
    diet_quality: str        # poor | adequate | good | excellent
    diet_notes: str          # e.g. "heavy starch, limited protein, occasional fast food"
    exercise_habit: str      # sedentary | occasional | regular
    healthcare_access: str   # public_hospital | private_clinic | pharmacy_only | none
    has_health_insurance: bool
    health_insurance_type: Optional[str] = None  # nhis | employer | private | none
    common_health_stressors: list[str]  # e.g. ["malaria", "hypertension", "stress"]
    mental_health_awareness: str  # low | growing | high


class AnnualCalendarEvent(BaseModel):
    month: int           # 1-12
    event: str
    financial_impact: str  # high | medium | low
    description: str


class AnnualCalendar(BaseModel):
    major_annual_expenses: list[AnnualCalendarEvent]
    seasonal_income_pattern: str  # stable | higher_q4 | lower_q1 | irregular
    holiday_pattern: str          # stays_local | visits_family | travels
    major_annual_events: list[str]  # e.g. ["Ramadan", "back-to-school", "Christmas gathering"]


class AspirationsAndFears(BaseModel):
    top_aspirations: list[str]   # 3-5 items, specific and grounded
    top_worries: list[str]       # 3-5 items, specific and grounded
    five_year_goal: str
    financial_trajectory: str    # improving | stable | deteriorating
    attitude_toward_future: str  # optimistic | cautious | pessimistic | resigned


# ---------------------------------------------------------------------------
# Top-level profile
# ---------------------------------------------------------------------------

class SegmentLifeProfile(BaseModel):
    """
    Full simulated life profile for a typical member of a demographic segment.
    Generated once per country/segment pair, reused across all persona instances.
    """
    # Identity
    country_iso: str
    segment_key: str
    segment_description: str
    persona_archetype: str   # e.g. "the commuting junior professional"
    narrative_summary: str   # 3–4 sentence vivid portrait, first-person ready

    # Life dimensions
    housing: HousingProfile
    occupation: OccupationProfile
    monthly_budget: MonthlyBudget
    daily_routine: DailyRoutine
    consumption: ConsumptionAtlas
    digital_social: DigitalSocialProfile
    health: HealthWellbeing
    annual_calendar: AnnualCalendar
    aspirations: AspirationsAndFears

    # Survey-relevant quick-reference (pre-extracted for fast prompt injection)
    survey_relevant_facts: list[str] = Field(
        description=(
            "10–15 specific, concrete facts about this persona's life that are most "
            "likely to influence survey responses. Written as third-person statements. "
            "e.g. 'Spends 28% of income on rent and feels housing insecurity acutely.'"
        )
    )

    # Provenance
    generated_at: datetime
    llm_model_used: str
    generation_context: dict = Field(
        default_factory=dict,
        description="WSS snapshot and other context used at generation time"
    )
    schema_version: str = "1.0"
