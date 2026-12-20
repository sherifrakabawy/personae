# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
RDR Generator: LLM-backed gap filler for missing reference distributions.

When the RDR has no empirical entry for a question+country combination,
this module uses an LLM to synthesise a plausible reference distribution
and caches it to disk under domains/generated/.

Generated entries are clearly flagged — they are directional estimates, not
verified empirical data. The cache means each question is only generated once.

Usage (called automatically by ValidationRunner via ensure_rdr_coverage):
    await ensure_rdr_coverage(questions, country_iso="EG")
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_GENERATED_DIR = Path(__file__).parent / "domains" / "generated"

_SYSTEM = """\
You are a survey methodology expert with deep knowledge of public opinion data \
across emerging markets. You will be given a survey question and a country, and \
you must estimate the most plausible real-world distribution of responses for \
that country's adult population.

Base your estimate on your knowledge of published surveys (Gallup, Pew, WVS, \
Afrobarometer, Arab Barometer, Findex, regional barometers). Be realistic — \
do not default to uniform distributions. Reflect known attitudes and conditions \
in that country.

Return ONLY valid JSON, no prose outside it.
"""

_PROMPT_MC = """\
Country: {country_name} ({country_iso})
Question type: multiple_choice
Question: {question_text}
Options: {options}

Estimate the proportion of adults in {country_name} who would choose each option.
Proportions must sum to 1.0. Use your best knowledge of published survey data.

Return JSON:
{{
  "question_topic": "short topic phrase (4-6 words)",
  "proportions": {{
    "<option label>": <float proportion>,
    ...
  }},
  "mean_n_respondents": <typical sample size for this kind of question, e.g. 1000>,
  "source_basis": "brief description of which surveys or data informed this estimate",
  "confidence": "high | medium | low"
}}
"""

_PROMPT_LIKERT = """\
Country: {country_name} ({country_iso})
Question type: likert (scale 1 to {scale_max})
Question: {question_text}

Estimate the mean and standard deviation of responses on a {scale_min}–{scale_max} scale \
for the adult population of {country_name}.

Return JSON:
{{
  "question_topic": "short topic phrase (4-6 words)",
  "mean": <float>,
  "std_dev": <float>,
  "mean_n_respondents": <typical sample size, e.g. 1000>,
  "source_basis": "brief description of which surveys or data informed this estimate",
  "confidence": "high | medium | low"
}}
"""

_COUNTRY_NAMES = {
    "EG": "Egypt", "NG": "Nigeria", "KE": "Kenya", "ZA": "South Africa",
    "MA": "Morocco", "TN": "Tunisia", "GH": "Ghana", "ET": "Ethiopia",
    "PK": "Pakistan", "BD": "Bangladesh", "IN": "India", "BR": "Brazil",
    "MX": "Mexico", "ID": "Indonesia", "PH": "Philippines",
}


def _slug(text: str) -> str:
    """Convert question text to a filesystem-safe slug."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text[:60].strip("_")


def _cache_path(country_iso: str, question_slug: str) -> Path:
    return _GENERATED_DIR / f"{country_iso.lower()}_{question_slug}.yaml"


def _already_cached(country_iso: str, question_slug: str) -> bool:
    return _cache_path(country_iso, question_slug).exists()


def _write_yaml(country_iso: str, question_slug: str, entry_dict: dict):
    _GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(country_iso, question_slug)
    payload = {"entries": [entry_dict]}
    with open(path, "w") as f:
        yaml.dump(payload, f, default_flow_style=False, allow_unicode=True)
    logger.info("RDR generator: cached %s", path.name)


async def _generate_entry(
    question_text: str,
    question_type: str,
    options: Optional[list[str]],
    scale: Optional[dict],
    country_iso: str,
    api_key: Optional[str],
    model: str,
) -> Optional[dict]:
    """Call LLM to generate a single RDR entry. Returns a dict ready for YAML serialisation."""
    import litellm

    country_name = _COUNTRY_NAMES.get(country_iso.upper(), country_iso)

    if question_type == "multiple_choice" and options:
        prompt = _PROMPT_MC.format(
            country_name=country_name,
            country_iso=country_iso,
            question_text=question_text,
            options=", ".join(f'"{o}"' for o in options),
        )
    elif question_type == "likert":
        sc = scale or {}
        prompt = _PROMPT_LIKERT.format(
            country_name=country_name,
            country_iso=country_iso,
            question_text=question_text,
            scale_min=sc.get("min", 1),
            scale_max=sc.get("max", 5),
        )
    else:
        return None  # open_text and other types — no distribution to generate

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "user", "content": "Reply with a single valid JSON object only. No markdown, no code fences."},
    ]

    kwargs: dict = dict(model=model, messages=messages, temperature=0.3, max_tokens=600)
    if api_key:
        kwargs["api_key"] = api_key
    litellm.drop_params = True

    raw = ""
    for attempt in range(3):
        try:
            response = await litellm.acompletion(**kwargs)
            raw = (response.choices[0].message.content or "").strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            data = json.loads(raw)
            break
        except json.JSONDecodeError:
            logger.warning("RDR generator: JSON parse failed (attempt %d): %r", attempt + 1, raw[:150])
            if attempt < 2:
                await asyncio.sleep(5)
            else:
                return None
        except Exception as exc:
            exc_str = str(exc).lower()
            wait = 30 if ("rate limit" in exc_str or "429" in exc_str or "overloaded" in exc_str) else 5
            logger.warning("RDR generator: LLM call failed (attempt %d): %s", attempt + 1, exc)
            if attempt < 2:
                await asyncio.sleep(wait)
            else:
                return None

    topic = data.get("question_topic", _slug(question_text)[:50])
    n = int(data.get("mean_n_respondents", 1000))
    source_basis = data.get("source_basis", "LLM estimate")
    confidence = data.get("confidence", "low")

    entry: dict = {
        "question_topic": topic,
        "question_type": question_type,
        "question_text_example": question_text[:200],
        "population": f"{country_name} adults (LLM estimate)",
        "country_iso": country_iso.upper(),
        "source_name": "LLM-generated estimate",
        "source_year": 2026,
        "source_citation": f"Auto-generated by Personae RDR Generator. Basis: {source_basis}",
        "applicability_notes": (
            f"AUTO-GENERATED — directional estimate only, not verified empirical data. "
            f"LLM confidence: {confidence}. Replace with real survey data when available."
        ),
        "schema_version": "1.0",
        "distribution": {"n_respondents": n},
    }

    if question_type == "multiple_choice" and "proportions" in data:
        # Normalise proportions to sum to 1.0
        props = {str(k): float(v) for k, v in data["proportions"].items()}
        total = sum(props.values()) or 1.0
        entry["distribution"]["proportions"] = {k: round(v / total, 4) for k, v in props.items()}
    elif question_type == "likert":
        if "mean" in data:
            entry["distribution"]["mean"] = float(data["mean"])
        if "std_dev" in data:
            entry["distribution"]["std_dev"] = float(data["std_dev"])

    return entry


async def ensure_rdr_coverage(
    questions: list[dict],
    country_iso: str,
    llm_config: Optional[dict] = None,
) -> int:
    """
    For each question that has no RDR match, generate and cache a reference distribution.

    questions: list of dicts with keys: id, type, text, options (optional), scale (optional)
    country_iso: e.g. "EG"
    llm_config: optional dict with model, etc.

    Returns the number of entries newly generated.
    """
    cfg = llm_config or {}
    model = cfg.get("model", "claude-haiku-4-5-20251001")
    api_key = (
        os.getenv("CUSTOM_LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or None
    )

    generated = 0

    for q in questions:
        qtype = q.get("type", "")
        qtext = q.get("text", "")
        options = q.get("options") or []
        scale = q.get("scale") or {}

        if qtype == "open_text":
            continue  # no distribution to generate

        slug = _slug(qtext)

        # Skip if already cached on disk (generated or real)
        if _already_cached(country_iso, slug):
            logger.debug("RDR generator: cache hit for %s/%s", country_iso, slug)
            continue

        logger.info("RDR generator: generating entry for %r [%s/%s]", qtext[:60], country_iso, qtype)
        entry = await _generate_entry(
            question_text=qtext,
            question_type=qtype,
            options=options,
            scale=scale,
            country_iso=country_iso,
            api_key=api_key,
            model=model,
        )

        if entry:
            _write_yaml(country_iso, slug, entry)
            generated += 1
        else:
            logger.warning("RDR generator: failed to generate entry for %r", qtext[:60])

    if generated:
        logger.info("RDR generator: generated %d new entries for %s", generated, country_iso)

    return generated
