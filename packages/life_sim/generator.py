# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
SegmentLifeGenerator: multi-step LLM pipeline that simulates a year in the life
of a typical member of a demographic segment.

Pipeline (9 steps, each an LLM call):
  1. life_foundation   — household, occupation, neighbourhood
  2. monthly_budget    — line-item finances
  3. daily_routine     — weekday + weekend hour-by-hour
  4. consumption       — shopping, brands, services, mobility
  5. digital_social    — apps, media, community, civic
  6. health            — diet, healthcare, stress
  7. annual_calendar   — seasonal events, school terms, major expenses
  8. aspirations       — goals, fears, trajectory
  9. synthesis         — narrative summary + survey-relevant facts

Steps 1–8 run concurrently. Step 9 synthesises their outputs.
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import litellm

logger = logging.getLogger(__name__)

PROFILES_DIR = Path(__file__).parent / "profiles"

# ---------------------------------------------------------------------------
# System prompt — shared across all steps
# ---------------------------------------------------------------------------

_SYSTEM = """\
You are a social anthropologist and development economist with deep country-specific \
knowledge. You are building a detailed, realistic profile of a TYPICAL person in a \
specific demographic segment — not an extreme or exceptional case, but a plausible \
median member of that segment.

Ground every detail in real, country-specific specifics:
- Use real neighbourhood names, real supermarket/app names, real transport options
- Use local currency context (translate to USD for the budget schema)
- Reflect country-specific cultural practices (Ramadan, school term dates, salary norms)
- Be specific: "₦180,000/month junior accountant in Ikeja" beats "middle-income worker"
- Acknowledge tension and trade-offs: people have competing pressures

Return ONLY valid JSON matching the schema provided. No prose outside the JSON.
"""

# ---------------------------------------------------------------------------
# Step prompts
# ---------------------------------------------------------------------------

def _foundation_prompt(country_iso, country_name, segment_desc, context):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
{_context_block(context)}

Generate the life FOUNDATION for a typical person in this segment.

Return JSON matching this schema:
{json.dumps({
    "tenure": "renting",
    "dwelling_type": "apartment",
    "neighbourhood_type": "working_class",
    "neighbourhood_example": "Surulere, Lagos",
    "monthly_housing_cost_pct_income": 0.28,
    "cohabitants": "spouse and one infant",
    "home_ownership_aspiration": True,
    "sector": "logistics",
    "role": "junior accountant",
    "employer_type": "formal_sme",
    "employment_stability": "stable",
    "monthly_net_income_usd": 120.0,
    "income_variability": "fixed",
    "commute_method": "bus",
    "commute_duration_minutes": 80,
    "has_secondary_income": False,
    "secondary_income_description": None
}, indent=2)}
"""


def _budget_prompt(country_iso, country_name, segment_desc, context, foundation):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Foundation established: monthly net income ~${foundation.get('monthly_net_income_usd', 0):.0f} USD, \
{foundation.get('tenure', 'renting')}, {foundation.get('role', 'worker')}
{_context_block(context)}

Generate a realistic line-item MONTHLY BUDGET. All amounts in USD equivalent.

Return JSON:
{json.dumps({
    "net_income_usd": 120.0,
    "housing_usd": 30.0,
    "food_groceries_usd": 25.0,
    "transport_usd": 12.0,
    "utilities_usd": 8.0,
    "mobile_data_usd": 4.0,
    "education_usd": 0.0,
    "healthcare_usd": 3.0,
    "entertainment_usd": 5.0,
    "remittances_usd": 10.0,
    "debt_repayments_usd": 0.0,
    "savings_usd": 8.0,
    "discretionary_usd": 15.0,
    "financial_stress_level": "high",
    "month_end_balance": "break_even"
}, indent=2)}
"""


def _routine_prompt(country_iso, country_name, segment_desc, context, foundation):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Works as: {foundation.get('role', 'worker')}, commute: {foundation.get('commute_method', 'bus')} \
~{foundation.get('commute_duration_minutes', 60)} min
{_context_block(context)}

Generate realistic DAILY ROUTINES (weekday and weekend pattern).
Use country-specific details: local food names, real transport options, cultural practices.

Return JSON:
{json.dumps({
    "wake_time": "05:30",
    "morning_routine": "Prays Fajr, showers, helps wife with baby before leaving",
    "breakfast_habit": "street_food",
    "commute_description": "Bus from Surulere to Ikeja, often standing, 80 min",
    "work_hours": "08:00-17:30",
    "lunch_habit": "street_food",
    "evening_routine": "Returns home ~19:30, eats dinner, watches Channels TV, checks WhatsApp",
    "dinner_habit": "home_cooked",
    "bedtime": "22:30",
    "weekend_pattern": "Church Sunday morning, visits parents in Mushin on alternate weekends, local football watching with friends"
}, indent=2)}
"""


def _consumption_prompt(country_iso, country_name, segment_desc, context, foundation, budget):
    disposable = budget.get("discretionary_usd", 0)
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Monthly disposable income: ~${disposable:.0f} USD. Payment: local context.
{_context_block(context)}

Generate a CONSUMPTION ATLAS — where this person shops, what brands, which services.
Use REAL local brand/app/service names specific to {country_name}.
Examples for Nigeria: Shoprite, Jumia, Bolt, OPay, GTBank, Glo, Indomie, Bigi drinks.

Return JSON:
{json.dumps({
    "grocery_channel": "both",
    "grocery_frequency": "weekly",
    "preferred_grocery_stores": ["local market in Surulere", "Shoprite on payday"],
    "brand_orientation": "price_driven",
    "restaurant_frequency": "1-2x_month",
    "restaurant_type": "street_food",
    "fashion_approach": "fast_fashion",
    "technology_tier": "mid_range_smartphone",
    "financial_services": ["GTBank", "OPay"],
    "payment_method": "mixed",
    "ecommerce_usage": "occasionally",
    "ecommerce_platforms": ["Jumia"],
    "mobility_services": ["public_bus", "Bolt_for_late_nights"]
}, indent=2)}
"""


def _digital_social_prompt(country_iso, country_name, segment_desc, context):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
{_context_block(context)}

Generate DIGITAL LIFE and SOCIAL/CIVIC profile.
Use country-specific platforms and community patterns.

Return JSON:
{json.dumps({
    "smartphone_hours_per_day": 3.5,
    "primary_social_platforms": ["WhatsApp", "Facebook", "Twitter/X"],
    "news_sources": ["Channels TV", "Pulse Nigeria", "Twitter trending"],
    "uses_streaming": False,
    "streaming_platforms": [],
    "banking_digital_vs_branch": "mostly_digital",
    "whatsapp_groups": "Active in 4-5 groups: family, work colleagues, church, neighbourhood security",
    "community_involvement": "religious",
    "religious_practice": "regular",
    "civic_engagement": "occasional_voter"
}, indent=2)}
"""


def _health_prompt(country_iso, country_name, segment_desc, context, budget):
    healthcare_usd = budget.get("healthcare_usd", 0)
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Monthly healthcare budget: ~${healthcare_usd:.0f} USD
{_context_block(context)}

Generate HEALTH AND WELLBEING profile.
Be realistic about access constraints in {country_name} — public vs private, insurance coverage, common conditions.

Return JSON:
{json.dumps({
    "diet_quality": "adequate",
    "diet_notes": "Heavy on rice, beans, plantain. Limited vegetables. Street food 2-3x/week.",
    "exercise_habit": "occasional",
    "healthcare_access": "pharmacy_only",
    "has_health_insurance": False,
    "health_insurance_type": None,
    "common_health_stressors": ["malaria", "hypertension risk", "work stress"],
    "mental_health_awareness": "low"
}, indent=2)}
"""


def _calendar_prompt(country_iso, country_name, segment_desc, context, foundation):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Religion/culture context: use country-specific calendar events.
{_context_block(context)}

Generate ANNUAL CALENDAR — major financial events and seasonal patterns across the year.
Include: school fees, religious festivals (Eid, Christmas, Passover as relevant), harvest/bonus seasons,
rent review dates, back-to-school, tax season, etc. for {country_name}.

Return JSON:
{json.dumps({
    "major_annual_expenses": [
        {"month": 1, "event": "January school fees", "financial_impact": "high", "description": "Primary school term 1 fees due"},
        {"month": 4, "event": "Easter spending", "financial_impact": "medium", "description": "Gifts, travel to hometown"},
        {"month": 9, "event": "Back-to-school September", "financial_impact": "high", "description": "School uniforms, books, term 3 fees"},
        {"month": 12, "event": "Christmas", "financial_impact": "high", "description": "Travel, gifts, new clothes"}
    ],
    "seasonal_income_pattern": "stable",
    "holiday_pattern": "visits_family",
    "major_annual_events": ["Christmas", "back-to-school", "Easter"]
}, indent=2)}
"""


def _aspirations_prompt(country_iso, country_name, segment_desc, context, foundation, budget):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}
Financial situation: monthly net ~${budget.get('net_income_usd', 0):.0f} USD, stress: {budget.get('financial_stress_level', 'moderate')}
{_context_block(context)}

Generate ASPIRATIONS AND FEARS — grounded in the realities of this person's life.
Be specific and human. Avoid generic platitudes.

Return JSON:
{json.dumps({
    "top_aspirations": [
        "Own a 3-bedroom house in a better neighbourhood before age 35",
        "Start a small logistics business with a van",
        "Give children better education than I had"
    ],
    "top_worries": [
        "School fees when son starts primary — current savings won't cover it",
        "Job security if the company downsizes",
        "Rising food prices eroding the little savings I have"
    ],
    "five_year_goal": "Save enough to buy a land plot in Ogun State and start construction",
    "financial_trajectory": "stable",
    "attitude_toward_future": "cautious"
}, indent=2)}
"""


def _synthesis_prompt(country_iso, country_name, segment_desc, all_steps: dict):
    return f"""Country: {country_name} ({country_iso})
Segment: {segment_desc}

Below are the results of a detailed life simulation for a typical member of this segment.
Synthesise them into:
1. A vivid persona_archetype label (4-6 words, e.g. "the commuting junior professional")
2. A narrative_summary (3-4 sentences, specific, first-person-ready, uses real place/brand names)
3. 12-15 survey_relevant_facts — the most survey-influential facts about this life,
   written as third-person statements, concrete and specific.
   e.g. "Spends 28% of income on rent — housing costs are a constant stressor."
   e.g. "Uses Bolt only for late nights — price-sensitive on transport."
   e.g. "Has no health insurance and avoids private clinics due to cost."

All assembled data:
{json.dumps(all_steps, indent=2, default=str)[:6000]}

Return JSON:
{json.dumps({
    "persona_archetype": "the commuting junior professional",
    "narrative_summary": "You are a 27-year-old junior accountant in Lagos...",
    "survey_relevant_facts": [
        "Rents in Surulere for 28% of income — housing costs are a constant source of stress.",
        "Commutes 80 minutes each way by bus — time-poor and physically drained by end of day.",
        "Monthly discretionary budget is under $20 — purchasing decisions are highly price-sensitive.",
        "Uses OPay for transfers but GTBank for salary — distrusts banks but values convenience.",
        "Has never had health insurance — avoids hospitals and relies on pharmacy consultations.",
        "Follows Arsenal FC — uses football as primary social bonding activity with male peers.",
        "Active in 4–5 WhatsApp groups — community information comes primarily through these.",
        "Primary news source is Twitter trending and Channels TV — skeptical of government media.",
        "Sends ₦15,000/month to parents in Mushin — family remittance is non-negotiable.",
        "Christmas and school fees are the two events that derail savings every year.",
        "Aspires to own a home before 35 — a realistic but pressured goal given current savings rate.",
        "Has used Bolt but defaults to public bus — rideshare is a luxury for special occasions."
    ]
}, indent=2)}
"""


def _context_block(context: dict) -> str:
    if not context:
        return ""
    lines = ["Economic context:"]
    for k, v in context.items():
        if v is not None:
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step executor
# ---------------------------------------------------------------------------

# Steps that produce verbose JSON and need more output tokens
_VERBOSE_STEPS = {"calendar", "routine", "consumption", "consumption_v2", "synthesis", "synthesis_v2"}

async def _call(model: str, prompt: str, step_name: str) -> dict:
    max_tokens = 2500 if step_name in _VERBOSE_STEPS else 1500
    for attempt in range(4):
        try:
            response = await litellm.acompletion(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "user", "content": "Reply with a single valid JSON object only. No markdown, no explanation, no code fences — just the raw JSON."},
                ],
                temperature=0.4,
                max_tokens=max_tokens,
            )
            raw = response.choices[0].message.content or "{}"
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            # For non-critical steps that are not injected into survey prompts,
            # don't retry on truncation — just return empty and continue.
            if step_name in _VERBOSE_STEPS and attempt == 0:
                logger.warning("Life sim step '%s' produced truncated JSON — skipping (not survey-critical)", step_name)
                return {}
            wait = 20 * (2 ** attempt)
            if attempt < 3:
                logger.warning("Life sim step '%s' attempt %d JSON parse failed: %s — retrying in %ds", step_name, attempt + 1, exc, wait)
                await asyncio.sleep(wait)
            else:
                logger.error("Life sim step '%s' failed after 4 attempts: %s", step_name, exc)
        except Exception as exc:
            exc_str = str(exc).lower()
            is_rate_limit = "rate limit" in exc_str or "429" in exc_str or "overloaded" in exc_str
            wait = (30 * (2 ** min(attempt, 3))) if is_rate_limit else (20 * (2 ** attempt))
            if attempt < 3:
                logger.warning("Life sim step '%s' attempt %d failed: %s — retrying in %ds", step_name, attempt + 1, exc, wait)
                await asyncio.sleep(wait)
            else:
                logger.error("Life sim step '%s' failed after 4 attempts: %s", step_name, exc)
    return {}


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

async def generate_segment_life_profile(
    country_iso: str,
    country_name: str,
    segment_key: str,
    segment_description: str,
    structural_context: Optional[dict] = None,
    llm_config: Optional[dict] = None,
) -> dict:
    """
    Run the full 9-step life simulation pipeline for one segment.

    Returns a dict matching the SegmentLifeProfile schema (not yet Pydantic-validated).
    Steps 1-8 run concurrently; step 9 synthesises.
    """
    model = (llm_config or {}).get("model", "gpt-4o")
    # Use a capable model — life simulation requires coherent multi-dimensional reasoning.
    # gpt-4o-mini works but produces thinner, less specific profiles.
    ctx = structural_context or {}

    logger.info(
        "Generating life profile: %s / %s (model=%s)", country_iso, segment_key, model
    )

    # Step 1: Foundation first (other steps depend on it)
    foundation = await _call(
        model,
        _foundation_prompt(country_iso, country_name, segment_description, ctx),
        "foundation",
    )

    # Steps 2-8: Run concurrently, each seeded by foundation
    budget, routine, consumption, digital, health, calendar, aspirations = (
        await asyncio.gather(
            _call(model, _budget_prompt(country_iso, country_name, segment_description, ctx, foundation), "budget"),
            _call(model, _routine_prompt(country_iso, country_name, segment_description, ctx, foundation), "routine"),
            _call(model, _consumption_prompt(country_iso, country_name, segment_description, ctx, foundation, {}), "consumption"),
            _call(model, _digital_social_prompt(country_iso, country_name, segment_description, ctx), "digital"),
            _call(model, _health_prompt(country_iso, country_name, segment_description, ctx, {}), "health"),
            _call(model, _calendar_prompt(country_iso, country_name, segment_description, ctx, foundation), "calendar"),
            _call(model, _aspirations_prompt(country_iso, country_name, segment_description, ctx, foundation, {}), "aspirations"),
        )
    )

    # Fill budget into consumption/health calls (they used {} above as stubs)
    # Re-run these two with actual budget data if budget is non-empty
    if budget:
        consumption, health = await asyncio.gather(
            _call(model, _consumption_prompt(country_iso, country_name, segment_description, ctx, foundation, budget), "consumption_v2"),
            _call(model, _health_prompt(country_iso, country_name, segment_description, ctx, budget), "health_v2"),
        )

    all_steps = {
        "foundation": foundation,
        "budget": budget,
        "routine": routine,
        "consumption": consumption,
        "digital_social": digital,
        "health": health,
        "annual_calendar": calendar,
        "aspirations": aspirations,
    }

    # Step 9: Synthesis
    synthesis = await _call(
        model,
        _synthesis_prompt(country_iso, country_name, segment_description, all_steps),
        "synthesis",
    )

    now = datetime.now(timezone.utc)

    profile = {
        "country_iso": country_iso,
        "segment_key": segment_key,
        "segment_description": segment_description,
        "persona_archetype": synthesis.get("persona_archetype", "typical resident"),
        "narrative_summary": synthesis.get("narrative_summary", ""),
        "housing": {
            "tenure": foundation.get("tenure", "renting"),
            "dwelling_type": foundation.get("dwelling_type", "apartment"),
            "neighbourhood_type": foundation.get("neighbourhood_type", "working_class"),
            "neighbourhood_example": foundation.get("neighbourhood_example", ""),
            "monthly_housing_cost_pct_income": foundation.get("monthly_housing_cost_pct_income", 0.3),
            "cohabitants": foundation.get("cohabitants", "alone"),
            "home_ownership_aspiration": foundation.get("home_ownership_aspiration", True),
        },
        "occupation": {
            "sector": foundation.get("sector", ""),
            "role": foundation.get("role", ""),
            "employer_type": foundation.get("employer_type", "formal_sme"),
            "employment_stability": foundation.get("employment_stability", "stable"),
            "monthly_net_income_usd": foundation.get("monthly_net_income_usd", 0),
            "income_variability": foundation.get("income_variability", "fixed"),
            "commute_method": foundation.get("commute_method", "bus"),
            "commute_duration_minutes": foundation.get("commute_duration_minutes", 45),
            "has_secondary_income": foundation.get("has_secondary_income", False),
            "secondary_income_description": foundation.get("secondary_income_description"),
        },
        "monthly_budget": budget,
        "daily_routine": routine,
        "consumption": consumption,
        "digital_social": digital,
        "health": health,
        "annual_calendar": calendar,
        "aspirations": aspirations,
        "survey_relevant_facts": synthesis.get("survey_relevant_facts", []),
        "generated_at": now.isoformat(),
        "llm_model_used": model,
        "generation_context": ctx,
        "schema_version": "1.0",
    }

    return profile


# ---------------------------------------------------------------------------
# Batch generation + caching
# ---------------------------------------------------------------------------

async def generate_and_cache_profile(
    country_iso: str,
    country_name: str,
    segment_key: str,
    segment_description: str,
    structural_context: Optional[dict] = None,
    llm_config: Optional[dict] = None,
    force_regenerate: bool = False,
) -> dict:
    """
    Generate a life profile and cache it to disk.
    Returns cached version if it exists and force_regenerate=False.
    """
    cache_path = PROFILES_DIR / f"{country_iso.lower()}_{segment_key}.json"

    if cache_path.exists() and not force_regenerate:
        logger.info("Loading cached life profile: %s", cache_path.name)
        with open(cache_path) as f:
            return json.load(f)

    profile = await generate_segment_life_profile(
        country_iso=country_iso,
        country_name=country_name,
        segment_key=segment_key,
        segment_description=segment_description,
        structural_context=structural_context,
        llm_config=llm_config,
    )

    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(profile, f, indent=2, default=str)
    logger.info("Life profile cached: %s", cache_path.name)

    return profile


def load_cached_profile(country_iso: str, segment_key: str) -> Optional[dict]:
    """Load a cached profile from disk. Returns None if not found."""
    cache_path = PROFILES_DIR / f"{country_iso.lower()}_{segment_key}.json"
    if not cache_path.exists():
        return None
    with open(cache_path) as f:
        return json.load(f)


async def generate_all_profiles(
    countries: list[tuple[str, str]],   # [(iso, name), ...]
    structural_contexts: Optional[dict] = None,   # {iso: context_dict}
    llm_config: Optional[dict] = None,
    force_regenerate: bool = False,
    concurrency: int = 3,             # max concurrent country×segment pairs
) -> dict[str, dict]:
    """
    Generate life profiles for all country/segment combinations.
    Returns {f"{iso}_{segment_key}": profile_dict}

    concurrency=3 means 3 segments generated in parallel at a time.
    Each segment itself runs 9 LLM calls, with steps 2-8 concurrent.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from packages.wss.fetchers.llm_synthesis import STANDARD_SEGMENTS

    tasks = []
    for country_iso, country_name in countries:
        ctx = (structural_contexts or {}).get(country_iso, {})
        for residence, age_band, description in STANDARD_SEGMENTS:
            from packages.wss.fetchers.llm_synthesis import build_segment_key
            key = build_segment_key(residence, age_band)
            tasks.append((country_iso, country_name, key, description, ctx))

    sem = asyncio.Semaphore(concurrency)
    results: dict[str, dict] = {}

    async def run_one(iso, name, key, desc, ctx):
        async with sem:
            profile = await generate_and_cache_profile(
                country_iso=iso,
                country_name=name,
                segment_key=key,
                segment_description=desc,
                structural_context=ctx,
                llm_config=llm_config,
                force_regenerate=force_regenerate,
            )
            return f"{iso}_{key}", profile

    outcomes = await asyncio.gather(*[run_one(*t) for t in tasks], return_exceptions=True)
    for item in outcomes:
        if isinstance(item, Exception):
            logger.error("Profile generation failed: %s", item)
        else:
            k, v = item
            results[k] = v

    return results
