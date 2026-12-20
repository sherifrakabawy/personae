# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Persona profiler — generates rich FacebookProfile objects from PersonaProfile.

One LLM call per persona.  Results can be cached to disk.

Usage:
    from packages.persona_core.profiler import generate_facebook_profile

    profile = await generate_facebook_profile(persona, api_key=key)
    # or for a list:
    profiles = await generate_facebook_profiles(personas, api_key=key, concurrency=3)
"""
from __future__ import annotations
import asyncio
import json
import pathlib
import re
from typing import Optional

from .schema import PersonaProfile, FacebookProfile

_CACHE_DIR = pathlib.Path(__file__).parents[2] / "output" / "profile_cache"

_PROFILE_PROMPT = """Generate a realistic Facebook profile for a fictional Egyptian persona.
All content should feel authentic — mix of Egyptian colloquial Arabic (عامية مصرية) and
natural English code-switching where appropriate for this persona's education and class.

Persona:
- Age: {age}
- Gender: {gender}
- Location: {city}
- Education: {education}
- Wealth tier: {wealth_tier}
- Marital status: {marital_status}
- Occupation: {occupation}

Return a JSON object with exactly these fields:

{{
  "full_name_ar": "Arabic full name",
  "full_name_en": "English transliteration",
  "username": "facebook username (lowercase, dots/numbers only)",
  "join_year": "year joined Facebook",
  "bio": "short profile bio in Egyptian Arabic",
  "cover_gradient": ["#hex1", "#hex2"],
  "avatar_color": "#hex",
  "backstory": "3-4 sentence rich backstory in English: who they are, key life facts, personality, daily concerns",
  "speech_style": "1-2 sentence description of how they write in Egyptian Arabic — formality, code-switching, emojis, vocabulary",
  "recent_life": "2-3 things currently on their mind (work, family, concerns, joys)",
  "about": {{
    "work": "job title and employer",
    "work_since": "year",
    "education_institution": "school or university name",
    "education_year": "graduation year",
    "current_city": "city/neighbourhood",
    "hometown": "origin city or village",
    "relationship_status": "relationship status",
    "birthday": "Day Month e.g. March 15",
    "languages": ["Arabic"]
  }},
  "life_events": [
    {{"year": 2010, "event": "description", "emoji": "🎓"}}
  ],
  "recent_posts": [
    {{
      "date": "2 days ago",
      "text": "post text in Egyptian Arabic",
      "reactions": {{"like": 4, "love": 12, "haha": 0, "wow": 0, "sad": 1, "angry": 0}},
      "comments_count": 3,
      "shares_count": 0
    }}
  ],
  "liked_pages": [
    {{"name": "page name", "category": "category", "emoji": "📰"}}
  ],
  "groups": [
    {{"name": "group name", "description": "brief description", "emoji": "👥"}}
  ],
  "friends_sample": [
    {{"name": "Full Arabic name", "initials": "ن م", "color": "#hex"}}
  ]
}}

Rules:
- 5 recent posts authentic to this persona's life stage and class
- 10 liked pages realistic for this persona
- 5 groups
- 12 friends with realistic Egyptian names
- 4-5 life events
- Return ONLY the JSON, no other text."""


def _cache_path(persona: PersonaProfile) -> pathlib.Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{persona.country}_{persona.segment_key()}_{persona.seed}"
    return _CACHE_DIR / f"{key}.json"


def _parse_response(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$",          "", raw, flags=re.MULTILINE)
    return json.loads(raw.strip())


def _dict_to_facebook_profile(d: dict) -> FacebookProfile:
    return FacebookProfile(
        full_name_ar  = d.get("full_name_ar", ""),
        full_name_en  = d.get("full_name_en", ""),
        username      = d.get("username", ""),
        join_year     = str(d.get("join_year", "")),
        bio           = d.get("bio", ""),
        avatar_color  = d.get("avatar_color", "#1877f2"),
        cover_gradient= d.get("cover_gradient", ["#1877f2", "#42b72a"]),
        about         = d.get("about", {}),
        life_events   = d.get("life_events", []),
        recent_posts  = d.get("recent_posts", []),
        liked_pages   = d.get("liked_pages", []),
        groups        = d.get("groups", []),
        friends_sample= d.get("friends_sample", []),
        backstory     = d.get("backstory", ""),
        speech_style  = d.get("speech_style", ""),
        recent_life   = d.get("recent_life", ""),
    )


async def generate_facebook_profile(
    persona: PersonaProfile,
    api_key: str,
    model: str = "claude-sonnet-4-6",
    use_cache: bool = True,
) -> FacebookProfile:
    """
    Generate (or load from cache) a FacebookProfile for a PersonaProfile.

    Args:
        persona:   The PersonaProfile to enrich.
        api_key:   Anthropic API key.
        model:     LLM model identifier.
        use_cache: If True, load from disk cache if available; save on first generation.

    Returns:
        FacebookProfile populated with name, bio, posts, friends, etc.
    """
    import litellm
    litellm.drop_params = True

    cache = _cache_path(persona)
    if use_cache and cache.exists():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            return _dict_to_facebook_profile(d)
        except Exception:
            pass  # regenerate on corrupt cache

    prompt = _PROFILE_PROMPT.format(
        age           = persona.age,
        gender        = persona.gender,
        city          = persona.city or persona.country.upper(),
        education     = persona.education,
        wealth_tier   = persona.wealth_tier,
        marital_status= persona.marital_status or "unknown",
        occupation    = persona.occupation or "not specified",
    )

    resp = await litellm.acompletion(
        model    = model,
        messages = [{"role": "user", "content": prompt}],
        temperature = 0.9,
        max_tokens  = 4000,
        api_key  = api_key,
    )
    raw = (resp.choices[0].message.content or "").strip()
    d   = _parse_response(raw)

    if use_cache:
        cache.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    return _dict_to_facebook_profile(d)


async def generate_facebook_profiles(
    personas: list[PersonaProfile],
    api_key: str,
    model: str = "claude-sonnet-4-6",
    concurrency: int = 3,
    use_cache: bool = True,
) -> list[FacebookProfile]:
    """
    Generate FacebookProfiles for a list of personas concurrently.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _one(p: PersonaProfile) -> FacebookProfile:
        async with sem:
            return await generate_facebook_profile(p, api_key, model, use_cache)

    return list(await asyncio.gather(*[_one(p) for p in personas]))
