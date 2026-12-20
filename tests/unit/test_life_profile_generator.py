# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for SegmentLifeGenerator — all LLM calls mocked."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# packages/ needs to be on the path
sys.path.insert(0, str(Path(__file__).parents[3]))


# ---------------------------------------------------------------------------
# Minimal valid profile JSON that the generator would produce for each step
# ---------------------------------------------------------------------------

_FOUNDATION = {
    "housing": {
        "tenure": "renting",
        "dwelling_type": "apartment",
        "neighbourhood_type": "middle_class",
        "neighbourhood_example": "Ikeja, Lagos",
        "monthly_housing_cost_pct_income": 0.28,
        "cohabitants": "spouse and one child",
        "home_ownership_aspiration": True,
    },
    "occupation": {
        "sector": "logistics",
        "role": "junior accountant",
        "employer_type": "formal_sme",
        "employment_stability": "stable",
        "monthly_net_income_usd": 320,
        "income_variability": "fixed",
        "commute_method": "bus",
        "commute_duration_minutes": 75,
        "has_secondary_income": False,
        "secondary_income_description": None,
    },
}

_BUDGET = {
    "monthly_budget": {
        "net_income_usd": 320,
        "housing_usd": 90,
        "food_groceries_usd": 70,
        "transport_usd": 25,
        "utilities_usd": 20,
        "mobile_data_usd": 8,
        "education_usd": 10,
        "healthcare_usd": 10,
        "entertainment_usd": 5,
        "remittances_usd": 20,
        "debt_repayments_usd": 15,
        "savings_usd": 20,
        "discretionary_usd": 27,
        "financial_stress_level": "moderate",
        "month_end_balance": "break_even",
    }
}

_ROUTINE = {
    "daily_routine": {
        "wake_time": "05:30",
        "morning_routine": "Quick prayer, tea, get kids ready",
        "breakfast_habit": "home",
        "commute_description": "BRT bus to Ikeja",
        "work_hours": "08:00–17:00",
        "lunch_habit": "packed",
        "evening_routine": "Market, cook, TV",
        "dinner_habit": "home_cooked",
        "bedtime": "22:00",
        "weekend_pattern": "Church, family time, market runs",
    }
}

_CONSUMPTION = {
    "consumption": {
        "grocery_channel": "local_market",
        "grocery_frequency": "2-3x_week",
        "preferred_grocery_stores": ["Mile 12 Market", "Shoprite occasionally"],
        "brand_orientation": "price_driven",
        "restaurant_frequency": "rarely",
        "restaurant_type": "street_food",
        "fashion_approach": "fast_fashion",
        "technology_tier": "mid_range_smartphone",
        "financial_services": ["GTBank", "OPay"],
        "payment_method": "mixed",
        "ecommerce_usage": "occasionally",
        "ecommerce_platforms": ["Jumia"],
        "mobility_services": ["Bolt", "public_bus"],
    }
}

_DIGITAL_SOCIAL = {
    "digital_social": {
        "smartphone_hours_per_day": 3.5,
        "primary_social_platforms": ["WhatsApp", "Facebook", "Instagram"],
        "news_sources": ["Channels TV", "Punch Online"],
        "uses_streaming": False,
        "streaming_platforms": [],
        "banking_digital_vs_branch": "mostly_digital",
        "whatsapp_groups": "Family group, church group, colleagues",
        "community_involvement": "religious",
        "religious_practice": "regular",
        "civic_engagement": "occasional_voter",
    }
}

_HEALTH = {
    "health": {
        "diet_quality": "adequate",
        "diet_notes": "Rice, beans, plantain, occasional fish",
        "exercise_habit": "sedentary",
        "healthcare_access": "public_hospital",
        "has_health_insurance": False,
        "health_insurance_type": None,
        "common_health_stressors": ["malaria", "hypertension risk"],
        "mental_health_awareness": "low",
    }
}

_CALENDAR = {
    "annual_calendar": {
        "major_annual_expenses": [
            {"month": 9, "event": "back-to-school", "financial_impact": "high", "description": "School fees"},
            {"month": 12, "event": "Christmas", "financial_impact": "high", "description": "Travel and gifts"},
        ],
        "seasonal_income_pattern": "stable",
        "holiday_pattern": "visits_family",
        "major_annual_events": ["Christmas", "Easter", "Back-to-school"],
    }
}

_ASPIRATIONS = {
    "aspirations": {
        "top_aspirations": ["Own a home", "Get an MBA", "Secure school for child"],
        "top_worries": ["Job loss", "Medical emergency", "Naira devaluation"],
        "five_year_goal": "Middle management and own a plot of land",
        "financial_trajectory": "stable",
        "attitude_toward_future": "cautious",
    }
}

_SYNTHESIS = {
    "persona_archetype": "the commuting junior professional",
    "narrative_summary": (
        "Chidi is a 29-year-old junior accountant in Ikeja, Lagos, navigating "
        "the daily BRT grind with quiet determination. He rents a two-bedroom "
        "flat in a middle-class neighbourhood with his wife and toddler, sending "
        "₦9,000/month home to his parents in Anambra. His financial life is a "
        "careful balancing act; OPay is his safety valve."
    ),
    "survey_relevant_facts": [
        "Spends 28% of income on rent and feels housing insecurity acutely.",
        "Has no health insurance; any medical bill is a financial emergency.",
        "Trusts mobile banking (OPay, GTBank) more than government institutions.",
        "Follows Nigerian news daily; high awareness of economic conditions.",
        "Aspires to home ownership as primary financial goal.",
    ],
}


def _make_llm_response(data: dict) -> MagicMock:
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message.content = json.dumps(data)
    mock.usage.prompt_tokens = 100
    mock.usage.completion_tokens = 200
    return mock


@pytest.fixture
def mock_llm_calls():
    """
    Patch litellm.acompletion to return realistic step responses.
    The generator makes 9 calls; we return appropriate data based on
    the order of calls.
    """
    call_count = 0
    step_responses = [
        _make_llm_response(_FOUNDATION),           # 1: foundation
        _make_llm_response(_BUDGET),               # 2: budget
        _make_llm_response(_ROUTINE),              # 3: routine
        _make_llm_response(_CONSUMPTION),          # 4: consumption (with budget)
        _make_llm_response(_DIGITAL_SOCIAL),       # 5: digital/social
        _make_llm_response(_HEALTH),               # 6: health (with budget)
        _make_llm_response(_CALENDAR),             # 7: calendar
        _make_llm_response(_ASPIRATIONS),          # 8: aspirations
        _make_llm_response(_SYNTHESIS),            # 9: synthesis
    ]

    async def _side_effect(*args, **kwargs):
        nonlocal call_count
        resp = step_responses[min(call_count, len(step_responses) - 1)]
        call_count += 1
        return resp

    with patch("litellm.acompletion", side_effect=_side_effect) as mock:
        yield mock


@pytest.mark.asyncio
async def test_generates_profile(mock_llm_calls, tmp_path):
    from packages.life_sim import generator as gen_module
    # Redirect PROFILES_DIR to tmp_path
    original_dir = gen_module.PROFILES_DIR
    gen_module.PROFILES_DIR = tmp_path
    try:
        profile = await gen_module.generate_segment_life_profile(
            country_iso="NG",
            country_name="Nigeria",
            segment_key="urban_18_34",
            segment_description="urban residents, ages 18–34",
        )
        assert profile["country_iso"] == "NG"
        assert profile["segment_key"] == "urban_18_34"
        assert profile["persona_archetype"] == "the commuting junior professional"
        assert len(profile["survey_relevant_facts"]) >= 3
        assert "housing" in profile
        assert "occupation" in profile
        assert "monthly_budget" in profile
    finally:
        gen_module.PROFILES_DIR = original_dir


@pytest.mark.asyncio
async def test_caches_to_disk(mock_llm_calls, tmp_path):
    from packages.life_sim import generator as gen_module
    original_dir = gen_module.PROFILES_DIR
    gen_module.PROFILES_DIR = tmp_path
    try:
        await gen_module.generate_and_cache_profile(
            country_iso="NG",
            country_name="Nigeria",
            segment_key="urban_18_34",
            segment_description="urban residents, ages 18–34",
        )
        cache_path = tmp_path / "ng_urban_18_34.json"
        assert cache_path.exists()
        cached = json.loads(cache_path.read_text())
        assert cached["country_iso"] == "NG"
    finally:
        gen_module.PROFILES_DIR = original_dir


@pytest.mark.asyncio
async def test_uses_cache_on_second_call(tmp_path):
    from packages.life_sim import generator as gen_module
    original_dir = gen_module.PROFILES_DIR
    gen_module.PROFILES_DIR = tmp_path

    # Pre-populate cache
    cached_profile = {"country_iso": "NG", "segment_key": "urban_18_34", "cached": True}
    cache_path = tmp_path / "ng_urban_18_34.json"
    cache_path.write_text(json.dumps(cached_profile))

    try:
        with patch("litellm.acompletion") as mock_llm:
            result = await gen_module.generate_and_cache_profile(
                country_iso="NG",
                country_name="Nigeria",
                segment_key="urban_18_34",
                segment_description="urban residents, ages 18–34",
                force_regenerate=False,
            )
            mock_llm.assert_not_called()
            assert result["cached"] is True
    finally:
        gen_module.PROFILES_DIR = original_dir


def test_load_cached_profile_returns_none_when_missing(tmp_path):
    from packages.life_sim import generator as gen_module
    original_dir = gen_module.PROFILES_DIR
    gen_module.PROFILES_DIR = tmp_path
    try:
        result = gen_module.load_cached_profile("XX", "urban_18_34")
        assert result is None
    finally:
        gen_module.PROFILES_DIR = original_dir
