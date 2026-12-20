# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
IndividualProfileGenerator: one-call LLM individualiser.

Takes a segment archetype (the rich 9-step profile) plus sampled individual
demographics and generates a unique individual-level variation in a single
LLM call.  Results are cached on disk keyed by
  {country_iso}_{segment_key}_{seed}.json

The individual profile adds:
  - A full name (culturally appropriate)
  - A specific sub-neighbourhood / street / village name
  - Employment details specific to this individual
  - 4–6 personal life facts that differ from the segment median
  - A personal banking/financial history note
  - A disposition modifier (optimistic / cautious / trusting / sceptical)

This sits on top of the segment archetype: the archetype provides structural
grounding (income range, occupation type, daily routine, consumption patterns),
while the individual profile provides the unique voice.
"""
import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

import litellm

logger = logging.getLogger(__name__)

_PROFILES_DIR = Path(__file__).parent / "individual_profiles"

_SYSTEM = """\
You are a social anthropologist creating a unique individual within a demographic segment.
You will be given a segment archetype (the typical profile for this group) and individual
demographic attributes. Your job is to create a realistic INDIVIDUAL VARIATION — not a
clone of the archetype, but a specific person whose life differs in plausible ways while
remaining consistent with their demographic position.

Vary from the archetype in concrete ways:
- Give a specific full name (culturally authentic for the country/religion)
- Choose a specific sub-neighbourhood, village, or street
- Adjust employment details to this specific person (exact job title, employer type)
- Create 4–6 personal life facts that make this person distinct
- Add a personal financial history note (one meaningful banking/money experience)
- Assign a disposition that colours their survey responses
- Add attitudinal dimensions that shape how they engage with brands, technology, and risk
- Add entertainment and cultural preferences grounded in their context
- Assign religiosity level (devout/observant/nominal/secular) consistent with their background
- Specify employment sector (public/private_formal/private_informal/self_employed)
- Note ethnic/tribal background if it is socially meaningful in their country
- Describe the concrete personal impact of recent inflation on their household
- Describe 1-2 genuine sources of resilience or stability in their life (most people have something — family, faith, a skill, a stable aspect of work)

Return ONLY valid JSON — no prose outside it.
"""

_PROMPT_TEMPLATE = """\
Country: {country_name} ({country_iso})
Segment key: {segment_key}
Individual demographics:
{demographics_block}

Segment archetype (structural baseline):
{archetype_summary}

Generate a unique individual within this segment. Return JSON matching this schema:
{{
  "full_name": "string — culturally authentic full name",
  "sub_location": "string — specific neighbourhood, village street, or landmark (real place name)",
  "occupation_detail": "string — specific job title, employer name/type, tenure",
  "monthly_net_income_usd": number — individual income (may vary ±30% from archetype baseline),
  "household_detail": "string — specific household composition for this person",
  "personal_facts": [
    "string — fact 1: something specific about finances, work, or family",
    "string — fact 2: something about daily habits or constraints",
    "string — fact 3: a recent life event (positive or negative)",
    "string — fact 4: an aspiration or worry specific to this person",
    "string — fact 5 (optional): a relationship or community tie"
  ],
  "financial_history_note": "string — one meaningful personal experience with money, banking, or credit",
  "disposition": "one of: optimistic | realistic | cautious | sceptical | resigned | determined",
  "disposition_reason": "string — one sentence explaining why this person has this disposition",
  "political_orientation": "one of: conservative | moderate_conservative | centrist | moderate_progressive | progressive | apolitical — choose what fits this individual's background, age, religion, and education",
  "gender_role_orientation": "one of: traditional | moderate_traditional | moderate_egalitarian | egalitarian — this person's actual personal view on gender roles. Traditional means they genuinely believe men and women have distinct God-given roles, the husband leads the household, and women's primary role is home and children. Use base rates: in Egypt ~35% of adults hold traditional or moderate_traditional views, ~45% moderate_egalitarian, ~20% egalitarian. Do NOT default to egalitarian — assign honestly based on age, education, religiosity, and residence.",
  "religiosity": "one of: devout | observant | nominal | secular — how actively this person practises their religion; inform from age, education, and cultural context",
  "employment_sector": "one of: public | private_formal | private_informal | self_employed | unemployed | student — the actual sector this person works in",
  "ethnic_background": "string — specific ethnic, tribal, or regional identity relevant in this country (e.g. 'Yoruba', 'Nubian', 'Coptic', 'Hausa', 'Cape Malay'); use 'Arab Egyptian' if mainstream majority in Egypt; omit if not meaningful",
  "inflation_impact_note": "string — one concrete sentence on how recent price rises have affected this specific person's daily life (food, transport, rent, utilities); be specific to their income level and location",
  "resilience_note": "string — 1-2 specific things that genuinely give this person stability, meaning, or measured optimism: e.g. a strong family support network, a secure job, a skill that keeps them employed, a faith-based sense of patience, a child's recent success. Be honest — not falsely cheerful, but not uniformly bleak. Most people have something.",
  "risk_tolerance": "one of: low | medium | high",
  "debt_attitude": "one of: averse | pragmatic | comfortable",
  "brand_loyalty_vs_price": "one of: strong_brand_loyalty | balanced | strong_price_sensitivity",
  "tech_adoption_tier": "one of: early_adopter | mainstream | late_adopter | non_adopter",
  "entertainment_preferences": {{
    "sports": ["list 1–3 sports or teams this person follows, or empty list if not interested"],
    "music_genres": ["list 1–3 genres they actually listen to, grounded in their culture and class"],
    "favorite_artists": ["list 1–2 specific real artist names they know and like"],
    "media_habits": "one sentence: how they consume entertainment (e.g. free YouTube, satellite TV, social media clips)"
  }}
}}
"""


def _archetype_summary(profile: dict) -> str:
    """Extract the most relevant fields from a segment archetype for the prompt."""
    parts = []
    if arch := profile.get("persona_archetype"):
        parts.append(f"Archetype: {arch}")
    if narrative := profile.get("narrative_summary"):
        # Trim to first 300 chars to save tokens
        parts.append(f"Narrative: {narrative[:300]}…" if len(narrative) > 300 else f"Narrative: {narrative}")
    occ = profile.get("occupation", {})
    if occ:
        parts.append(
            f"Occupation: {occ.get('role','?')} in {occ.get('sector','?')}, "
            f"~${occ.get('monthly_net_income_usd', 0):.0f}/mo, {occ.get('stability','?')}"
        )
    budget = profile.get("monthly_budget", {})
    if stress := budget.get("financial_stress_level"):
        parts.append(f"Financial stress: {stress}")
    if facts := profile.get("survey_relevant_facts"):
        parts.append("Key segment facts:")
        for f in facts[:5]:
            parts.append(f"  • {f}")
    return "\n".join(parts)


def _demographics_block(attributes: dict) -> str:
    return "\n".join(f"  {k}: {v}" for k, v in sorted(attributes.items()))


async def generate_individual_profile(
    country_iso: str,
    country_name: str,
    segment_key: str,
    attributes: dict,
    segment_archetype: dict,
    persona_seed: int,
    llm_config: Optional[dict] = None,
    force_regenerate: bool = False,
) -> dict:
    """
    Generate (or load from cache) an individual-level profile.

    Returns a dict with keys: full_name, sub_location, occupation_detail,
    monthly_net_income_usd, household_detail, personal_facts,
    financial_history_note, disposition, disposition_reason.
    """
    cache_path = (
        _PROFILES_DIR
        / country_iso.lower()
        / f"{segment_key}_{persona_seed}.json"
    )

    if cache_path.exists() and not force_regenerate:
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get("full_name") and cached.get("personal_facts"):
                return cached
        except Exception:
            pass

    cfg = llm_config or {}
    model = cfg.get("model", "claude-haiku-4-5-20251001")
    temperature = float(cfg.get("temperature", 0.8))
    max_tokens = int(cfg.get("individual_max_tokens", 1600))

    import os as _os
    if base_url := _os.getenv("CUSTOM_LLM_BASE_URL"):
        litellm.api_base = base_url
    litellm.drop_params = True
    # Resolve API key: prefer CUSTOM_LLM_API_KEY, fall back to ANTHROPIC_API_KEY.
    # Pass explicitly to acompletion — litellm global api_key doesn't apply to Anthropic models.
    _resolved_api_key = _os.getenv("CUSTOM_LLM_API_KEY") or _os.getenv("ANTHROPIC_API_KEY") or None

    prompt = _PROMPT_TEMPLATE.format(
        country_name=country_name,
        country_iso=country_iso,
        segment_key=segment_key,
        demographics_block=_demographics_block(attributes),
        archetype_summary=_archetype_summary(segment_archetype),
    )

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "user", "content": (
            "Reply with a single valid JSON object only. "
            "No markdown, no explanation, no code fences — just the raw JSON."
        )},
    ]

    raw = ""
    for attempt in range(4):
        try:
            completion_kwargs = dict(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=persona_seed,
            )
            if _resolved_api_key:
                completion_kwargs["api_key"] = _resolved_api_key
            response = await litellm.acompletion(**completion_kwargs)
            raw = (response.choices[0].message.content or "").strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            profile = json.loads(raw)
            break
        except json.JSONDecodeError:
            logger.warning("Individual profile JSON parse failed (attempt %d): %r", attempt + 1, raw[:200])
            if attempt < 3:
                await asyncio.sleep(5 * (2 ** attempt))
            else:
                return {}
        except Exception as exc:
            exc_str = str(exc).lower()
            is_rate_limit = "rate limit" in exc_str or "429" in exc_str or "overloaded" in exc_str
            wait = (30 * (2 ** min(attempt, 3))) if is_rate_limit else (5 * (2 ** attempt))
            logger.warning("Individual profile LLM call failed (attempt %d): %s — retrying in %ds", attempt + 1, exc, wait)
            if attempt < 3:
                await asyncio.sleep(wait)
            else:
                return {}

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(cache_path, "w") as f:
            json.dump(profile, f, indent=2, default=str)
    except Exception as exc:
        logger.warning("Could not cache individual profile: %s", exc)

    return profile


def load_cached_individual_profile(
    country_iso: str,
    segment_key: str,
    persona_seed: int,
) -> Optional[dict]:
    """Load a cached individual profile. Returns None if not found or invalid."""
    cache_path = (
        _PROFILES_DIR
        / country_iso.lower()
        / f"{segment_key}_{persona_seed}.json"
    )
    if not cache_path.exists():
        return None
    try:
        with open(cache_path) as f:
            data = json.load(f)
        return data if data.get("full_name") and data.get("personal_facts") else None
    except Exception:
        return None
