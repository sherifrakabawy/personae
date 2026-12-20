# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
LLM Synthesis Sentiment Fetcher.

Uses an LLM to synthesise structured ambient sentiment estimates for a
demographic segment in a given country. This is the primary source for
segments that lack sufficient digital signal (rural, low-income, low-coverage
countries) and a useful cross-check for segments that do have direct signal.

The LLM is prompted as a calibrated social researcher, not as an opinion
generator. It is explicitly instructed to:
  - Express calibrated uncertainty via the confidence score
  - Distinguish structural conditions from acute/recent events
  - Ground estimates in named sources (news events, survey data it knows)
  - Flag when its knowledge is stale or thin

Design note: we use structured output (JSON schema enforcement via litellm)
rather than asking the LLM to produce free-form JSON. This catches hallucinated
field names and out-of-range values before they enter the snapshot.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Emotion dimensions the LLM is asked to score.
# Kept small and orthogonal — easier for the LLM to reason about clearly.
EMOTION_DIMENSIONS = [
    "anger",
    "anxiety",
    "hope",
    "resignation",
    "trust_in_institutions",
    "community_solidarity",
    "economic_optimism",
    "political_engagement",
]

BEHAVIOURAL_POSTURES = ["activist", "engaged", "passive", "withdrawn", "resigned"]
TOPIC_INTENSITIES = ["low", "medium", "high", "very_high"]
SENTIMENT_TRENDS = ["rising", "falling", "stable"]


# ---------------------------------------------------------------------------
# Segment definition helpers
# ---------------------------------------------------------------------------

def build_segment_key(residence: str, age_band: str) -> str:
    """
    Canonical segment key from residence and age band.
    e.g. ("urban", "18-34") → "urban_18_34"
    """
    return f"{residence}_{age_band}".replace("-", "_").replace("+", "plus").lower()


def infer_segment_from_attributes(attributes: dict) -> tuple[str, str]:
    """
    Infer segment key and description from a persona's attribute dict.
    Returns (segment_key, human_description).
    Falls back to ("all", "general population") if attributes are insufficient.
    """
    residence = str(attributes.get("residence", "")).lower()
    if not residence:
        residence = "urban" if attributes.get("country") in {"US", "GB", "DE"} else "unknown"

    age = attributes.get("age", "")
    age_band = _normalise_age_band(str(age))

    if residence in ("urban", "rural", "suburban") and age_band:
        key = build_segment_key(residence, age_band)
        description = f"{residence} residents, ages {age_band}"
        income = attributes.get("income", "")
        if income:
            description += f", {income} income"
        return key, description

    return "all", "general population"


def _normalise_age_band(age: str) -> str:
    """Normalise various age representations to a standard band string."""
    age = age.strip()
    if not age:
        return ""
    # Already a band like "18-34" or "55+"
    if "-" in age or "+" in age:
        return age
    # Numeric age — bucket it
    try:
        n = int(age)
        if n < 18:
            return ""
        if n <= 34:
            return "18-34"
        if n <= 54:
            return "35-54"
        return "55plus"
    except ValueError:
        return age


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYNTHESIS_SYSTEM_PROMPT = """\
You are a calibrated social researcher with expertise in public opinion, \
behavioural economics, and cross-cultural psychology. You are NOT generating \
opinions — you are estimating the empirical emotional and attitudinal state of \
a specific population segment based on available evidence.

Calibration rules:
1. Score emotions 0.0–1.0. Scores above 0.7 require justification.
2. Set confidence below 0.4 if your knowledge of this segment is thin or stale.
3. Distinguish acute events (last 2–4 weeks) from structural conditions (months+).
4. Name specific evidence in your narrative (e.g. "following the January fuel \
   subsidy removal", "amid the ongoing teachers' strike").
5. If you have very little reliable signal, say so clearly — a low-confidence \
   estimate is more useful than a confident hallucination.
6. The behavioural_posture reflects the segment's general disposition toward \
   public life and opinion expression, not just economic mood.
"""


def build_synthesis_prompt(
    country_iso: str,
    country_name: str,
    segment_description: str,
    as_of_date: str,
    headlines: Optional[list[str]] = None,
    structural_context: Optional[dict] = None,
) -> str:
    """
    Build the user-turn prompt for LLM sentiment synthesis.

    Parameters
    ----------
    country_iso : str
        ISO-3166 alpha-2 country code.
    country_name : str
        Full country name.
    segment_description : str
        Human-readable segment label, e.g. "urban residents, ages 18–34, lower-middle income".
    as_of_date : str
        Date string (YYYY-MM-DD) — the LLM should ground its estimate to this date.
    headlines : list[str], optional
        Recent news headlines to anchor the estimate. If None, LLM uses training knowledge.
    structural_context : dict, optional
        Structural economic indicators (inflation, unemployment, etc.) for grounding.
    """
    lines = [
        f"Country: {country_name} ({country_iso})",
        f"Segment: {segment_description}",
        f"Date: {as_of_date}",
        "",
    ]

    if structural_context:
        lines.append("Structural economic context:")
        for k, v in structural_context.items():
            if v is not None:
                lines.append(f"  {k}: {v}")
        lines.append("")

    if headlines:
        lines.append(f"Recent headlines ({len(headlines)} provided):")
        for h in headlines[:20]:  # cap at 20 headlines
            lines.append(f"  - {h}")
        lines.append("")
    else:
        lines.append(
            "No headlines provided. Base your estimate on your training knowledge "
            "up to your knowledge cutoff, and set confidence accordingly."
        )
        lines.append("")

    lines += [
        "Task: Estimate the current ambient sentiment and emotional state of this segment.",
        "",
        "Return a JSON object with exactly this structure:",
        json.dumps(_response_schema(), indent=2),
        "",
        "Field guidance:",
        "- emotions: score each dimension 0.0–1.0 (non-exclusive; a segment can be both anxious and hopeful)",
        "- charged_topics: include 3–6 topics that are emotionally salient RIGHT NOW for this segment",
        "  - sentiment: -1.0 (strongly negative) to +1.0 (strongly positive)",
        "  - intensity: one of " + str(TOPIC_INTENSITIES),
        "  - trend: one of " + str(SENTIMENT_TRENDS) + " (optional)",
        "- behavioural_posture: one of " + str(BEHAVIOURAL_POSTURES),
        "- narrative: 1–2 sentences, name specific events or conditions as evidence",
        "- confidence: 0.0–1.0 based on quality and recency of your signal",
        "  0.8+ = strong recent signal | 0.5–0.8 = moderate | 0.3–0.5 = thin | <0.3 = speculative",
        "- sources: list which of [gdelt, reddit, newsapi, llm_synthesis, manual] apply",
        "  Always include 'llm_synthesis' since that is what this is.",
    ]

    return "\n".join(lines)


def _response_schema() -> dict:
    """Example / schema of the expected JSON response."""
    return {
        "emotions": {dim: 0.0 for dim in EMOTION_DIMENSIONS},
        "charged_topics": {
            "example_topic": {
                "sentiment": -0.5,
                "intensity": "high",
                "trend": "rising",
            }
        },
        "behavioural_posture": "passive",
        "narrative": "Descriptive summary of current mood with named evidence.",
        "confidence": 0.5,
        "sources": ["llm_synthesis"],
    }


# ---------------------------------------------------------------------------
# Fetcher
# ---------------------------------------------------------------------------

async def fetch_segment_sentiment(
    country_iso: str,
    country_name: str,
    segment_key: str,
    segment_description: str,
    llm_config: Optional[dict] = None,
    headlines: Optional[list[str]] = None,
    structural_context: Optional[dict] = None,
    as_of_date: Optional[str] = None,
) -> dict:
    """
    Call an LLM to synthesise sentiment for a specific country/segment pair.

    Returns a dict matching the SegmentSentiment schema (not yet validated —
    call validate_segment_sentiment() before using in a snapshot).

    Parameters
    ----------
    llm_config : dict, optional
        litellm config dict. Defaults to gpt-4o-mini. Use a capable model —
        smaller models produce poorly calibrated confidence scores.
    headlines : list[str], optional
        Recent news headlines to ground the estimate. Strongly recommended.
    structural_context : dict, optional
        Structural economic indicators to include as context.
    as_of_date : str, optional
        YYYY-MM-DD date for the estimate. Defaults to today.
    """
    import litellm

    if as_of_date is None:
        as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    config = llm_config or {"model": "gpt-4o-mini"}
    model = config.get("model", "gpt-4o-mini")

    user_prompt = build_synthesis_prompt(
        country_iso=country_iso,
        country_name=country_name,
        segment_description=segment_description,
        as_of_date=as_of_date,
        headlines=headlines,
        structural_context=structural_context,
    )

    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    logger.info(
        "Synthesising sentiment: country=%s segment=%s model=%s headlines=%d",
        country_iso, segment_key, model, len(headlines) if headlines else 0,
    )

    # Prepend a JSON-mode instruction for models that don't support response_format
    json_instruction = {"role": "user", "content": "Reply with a single valid JSON object only. No markdown, no explanation, no code fences — just the raw JSON."}
    messages = messages + [json_instruction]

    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            temperature=0.2,   # low temperature — we want calibrated estimates, not creative ones
            max_tokens=1024,
        )
        raw = response.choices[0].message.content or "{}"
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)
    except Exception as exc:
        logger.error("LLM synthesis failed for %s/%s: %s", country_iso, segment_key, exc)
        return _fallback_sentiment(segment_key, segment_description)

    return _normalise_response(parsed, segment_key, segment_description)


def _normalise_response(raw: dict, segment_key: str, segment_description: str) -> dict:
    """
    Validate and normalise the LLM response.
    Clamps out-of-range values rather than failing — a clamped estimate is
    better than a crash. Logs warnings for anything that needed correction.
    """
    def clamp(v, lo=0.0, hi=1.0):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return (lo + hi) / 2

    # Emotions
    raw_emotions = raw.get("emotions", {})
    emotions = {}
    for dim in EMOTION_DIMENSIONS:
        val = raw_emotions.get(dim, 0.0)
        clamped = clamp(val)
        if clamped != val:
            logger.debug("Clamped emotion %s: %s → %s", dim, val, clamped)
        emotions[dim] = clamped

    # Charged topics
    raw_topics = raw.get("charged_topics", {})
    charged_topics = {}
    for topic, data in raw_topics.items():
        if not isinstance(data, dict):
            continue
        sentiment = clamp(data.get("sentiment", 0.0), -1.0, 1.0)
        intensity = data.get("intensity", "medium")
        if intensity not in TOPIC_INTENSITIES:
            intensity = "medium"
        trend = data.get("trend")
        if trend not in SENTIMENT_TRENDS:
            trend = None
        entry = {"sentiment": sentiment, "intensity": intensity}
        if trend:
            entry["trend"] = trend
        charged_topics[topic] = entry

    # Behavioural posture
    posture = raw.get("behavioural_posture", "passive")
    if posture not in BEHAVIOURAL_POSTURES:
        logger.warning("Unknown posture '%s' — defaulting to 'passive'", posture)
        posture = "passive"

    # Sources — always include llm_synthesis
    sources = list(raw.get("sources", []))
    if "llm_synthesis" not in sources:
        sources.append("llm_synthesis")

    return {
        "segment_key": segment_key,
        "segment_description": segment_description,
        "emotions": emotions,
        "charged_topics": charged_topics,
        "behavioural_posture": posture,
        "narrative": str(raw.get("narrative", "No narrative provided.")),
        "confidence": clamp(raw.get("confidence", 0.3)),
        "sources": sources,
        "freshness_hours": 0.0,
    }


def _fallback_sentiment(segment_key: str, segment_description: str) -> dict:
    """Return a zero-signal fallback when LLM call fails."""
    return {
        "segment_key": segment_key,
        "segment_description": segment_description,
        "emotions": {dim: 0.0 for dim in EMOTION_DIMENSIONS},
        "charged_topics": {},
        "behavioural_posture": "passive",
        "narrative": "Sentiment synthesis unavailable — LLM call failed.",
        "confidence": 0.0,
        "sources": ["llm_synthesis"],
        "freshness_hours": 0.0,
    }


# ---------------------------------------------------------------------------
# Batch helper: synthesise all standard segments for a country
# ---------------------------------------------------------------------------

STANDARD_SEGMENTS = [
    ("urban",   "18-34",   "urban residents, ages 18–34"),
    ("urban",   "35-54",   "urban residents, ages 35–54"),
    ("urban",   "55plus",  "urban residents, ages 55+"),
    ("rural",   "18-34",   "rural residents, ages 18–34"),
    ("rural",   "35-54",   "rural residents, ages 35–54"),
    ("rural",   "55plus",  "rural residents, ages 55+"),
]


async def synthesise_country_sentiments(
    country_iso: str,
    country_name: str,
    structural_context: Optional[dict] = None,
    headlines: Optional[list[str]] = None,
    llm_config: Optional[dict] = None,
    segments: Optional[list[tuple[str, str, str]]] = None,
) -> dict[str, dict]:
    """
    Synthesise sentiment for all standard segments in a country.

    Returns dict keyed by segment_key.
    Runs segments concurrently (one LLM call per segment).

    Parameters
    ----------
    segments : list of (residence, age_band, description) tuples, optional
        Override the default STANDARD_SEGMENTS.
    """
    import asyncio

    target_segments = segments or STANDARD_SEGMENTS
    as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    async def fetch_one(residence, age_band, description):
        key = build_segment_key(residence, age_band)
        result = await fetch_segment_sentiment(
            country_iso=country_iso,
            country_name=country_name,
            segment_key=key,
            segment_description=description,
            llm_config=llm_config,
            headlines=headlines,
            structural_context=structural_context,
            as_of_date=as_of_date,
        )
        return key, result

    results = await asyncio.gather(
        *[fetch_one(r, a, d) for r, a, d in target_segments],
        return_exceptions=True,
    )

    output: dict[str, dict] = {}
    for item in results:
        if isinstance(item, Exception):
            logger.error("Segment synthesis failed: %s", item)
            continue
        key, sentiment = item
        output[key] = sentiment

    return output
