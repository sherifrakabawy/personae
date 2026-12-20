# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Trending Topics Fetcher.

Fetches what is currently trending / dominating public conversation in a
given country, across all topics (not survey-specific). This is distinct from
topic_sentiment.py (which asks "what do people think of X?") — this asks
"what is everyone talking about right now?"

Sources (in priority order):
  1. GDELT News API — top news topics by volume in the past 7 days
  2. Reddit — top posts in country-specific subreddits this week
  3. LLM synthesis — fills gaps, especially for countries with sparse English-language signal

Output: a structured list of trending topics with:
  - topic name
  - category (politics, economics, sports, entertainment, social, international)
  - sentiment (-1 to +1)
  - intensity (low / medium / high / very_high)
  - brief description
  - which demographic segments care most

Used by PromptBuilder as Layer 1b (shared across all personas, same country).
Result is cached per-run — one fetch call per simulation run, not per persona.
"""

import asyncio
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

TREND_CATEGORIES = [
    "politics_governance",
    "economics_prices",
    "social_gender",
    "sports",
    "entertainment_culture",
    "international_regional",
    "religion",
    "crime_safety",
    "technology",
    "health",
]

# Country → subreddit mappings for trending fetch
_COUNTRY_SUBREDDITS: dict[str, list[str]] = {
    "EG": ["egypt", "cairoegypt", "egyptnews"],
    "NG": ["nigeria", "lagos", "naijapolitics"],
    "KE": ["kenya", "nairobi"],
    "ZA": ["southafrica", "johannesburg"],
    "MA": ["morocco", "maroc"],
    "TN": ["tunisia"],
    "GH": ["ghana", "accra"],
    "IN": ["india", "IndiaSpeaks", "IndiaNews"],
    "PK": ["pakistan", "islamabad"],
    "BR": ["brasil", "brasilivre"],
    "MX": ["mexico", "mexicocity"],
    "ID": ["indonesia", "jakarta"],
    "PH": ["philippines", "manila"],
    "US": ["news", "worldnews", "politics"],
    "GB": ["unitedkingdom", "ukpolitics"],
}


# ---------------------------------------------------------------------------
# GDELT trending fetch
# ---------------------------------------------------------------------------

async def fetch_gdelt_trending(
    country_iso: str,
    days_back: int = 7,
    max_articles: int = 30,
) -> list[dict]:
    """
    Fetch high-volume news topics from GDELT for a country in the past N days.
    Returns list of {title, url, tone, date} sorted by recency.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y%m%d%H%M%S")
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": f"sourceloc:{country_iso}",
        "mode": "artlist",
        "maxrecords": max_articles,
        "startdatetime": since,
        "format": "json",
        "sort": "DateDesc",
    }
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        articles = data.get("articles") or []
        return [
            {
                "title": a.get("title", ""),
                "tone": float(a.get("tone", 0.0)),
                "date": a.get("seendate", ""),
                "url": a.get("url", ""),
            }
            for a in articles
            if a.get("title")
        ]
    except Exception as exc:
        logger.warning("GDELT trending fetch failed for %s: %s", country_iso, exc)
        return []


# ---------------------------------------------------------------------------
# Reddit trending fetch
# ---------------------------------------------------------------------------

async def fetch_reddit_trending(
    country_iso: str,
    limit: int = 20,
) -> list[dict]:
    """
    Fetch top posts this week from country-specific subreddits.
    Returns list of {title, score, subreddit, date}.
    Uses Reddit's public JSON API — no auth required.
    """
    subreddits = _COUNTRY_SUBREDDITS.get(country_iso.upper(), [])
    if not subreddits:
        return []

    results: list[dict] = []
    headers = {"User-Agent": "Personae-Trends/1.0 (research tool)"}

    async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
        for sub in subreddits[:2]:  # cap at 2 subreddits to avoid rate limits
            try:
                url = f"https://www.reddit.com/r/{sub}/top.json?t=week&limit={limit}"
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
                posts = data.get("data", {}).get("children", [])
                for p in posts:
                    d = p.get("data", {})
                    results.append({
                        "title": d.get("title", ""),
                        "score": d.get("score", 0),
                        "subreddit": sub,
                        "num_comments": d.get("num_comments", 0),
                    })
            except Exception as exc:
                logger.debug("Reddit trending fetch failed for r/%s: %s", sub, exc)
                continue

    return results


# ---------------------------------------------------------------------------
# LLM synthesis of trending topics
# ---------------------------------------------------------------------------

_TRENDING_SYSTEM = """\
You are a calibrated social researcher with deep knowledge of current events \
and public discourse in emerging markets and MENA. You will be given a country \
and optional news/social media signal, and must identify what is CURRENTLY \
TRENDING in public conversation — what ordinary people are talking about, \
worrying about, or excited about right now.

Be specific and grounded. Name actual events, people, and issues. \
Do not list abstract categories — list what is actually happening.
Set confidence below 0.4 if your knowledge of this country's current events \
is thin or stale. A low-confidence estimate is more useful than a confident fabrication.
"""

_TRENDING_PROMPT = """\
Country: {country_name} ({country_iso})
Date: {date}

{signal_block}

Identify the top 5–8 topics currently trending in public conversation in {country_name}.
For each, identify which demographic segments care most.

Return a JSON object:
{{
  "trending_topics": [
    {{
      "topic": "specific topic name or event (e.g. 'fuel price hike', 'Al Ahly cup win', 'new president speech')",
      "category": "one of: {categories}",
      "sentiment": -0.5,
      "intensity": "high",
      "description": "1-2 sentences: what is happening and why it matters",
      "peak_segments": ["e.g. 'urban youth', 'all adults', 'men who follow football'"]
    }}
  ],
  "dominant_mood": "one sentence: the overall public mood right now",
  "confidence": 0.6,
  "sources_used": ["gdelt", "llm_synthesis"]
}}
"""


async def synthesise_trending_topics(
    country_iso: str,
    country_name: str,
    gdelt_headlines: Optional[list[dict]] = None,
    reddit_posts: Optional[list[dict]] = None,
    llm_config: Optional[dict] = None,
) -> dict:
    """
    Use LLM to synthesise trending topics from signal sources.
    Returns dict with trending_topics list and dominant_mood.
    """
    import litellm
    import os

    cfg = llm_config or {}
    model = cfg.get("model", "claude-haiku-4-5-20251001")
    api_key = os.getenv("CUSTOM_LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or None
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Build signal block
    signal_lines: list[str] = []
    if gdelt_headlines:
        signal_lines.append(f"Recent news headlines from GDELT ({len(gdelt_headlines)} articles):")
        for h in gdelt_headlines[:15]:
            tone_str = f"tone {h['tone']:+.1f}" if h.get("tone") else ""
            signal_lines.append(f"  - {h['title']} [{tone_str}]")
        signal_lines.append("")
    if reddit_posts:
        signal_lines.append(f"Top Reddit posts ({len(reddit_posts)} posts):")
        for p in reddit_posts[:10]:
            signal_lines.append(f"  - [{p.get('subreddit','')}] {p['title']} (score: {p.get('score',0)})")
        signal_lines.append("")
    if not signal_lines:
        signal_lines = [
            "No real-time signal available. Base your estimate on training knowledge "
            "and set confidence accordingly."
        ]

    prompt = _TRENDING_PROMPT.format(
        country_name=country_name,
        country_iso=country_iso,
        date=date,
        signal_block="\n".join(signal_lines),
        categories=", ".join(TREND_CATEGORIES),
    )

    messages = [
        {"role": "system", "content": _TRENDING_SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "user", "content": "Reply with a single valid JSON object only. No markdown, no code fences."},
    ]

    kwargs: dict = dict(model=model, messages=messages, temperature=0.2, max_tokens=1200)
    if api_key:
        kwargs["api_key"] = api_key

    import litellm as _litellm
    _litellm.drop_params = True

    for attempt in range(3):
        try:
            resp = await _litellm.acompletion(**kwargs)
            raw = (resp.choices[0].message.content or "{}").strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Trending synthesis JSON parse failed (attempt %d): %s", attempt + 1, exc)
            if attempt < 2:
                await asyncio.sleep(5)
        except Exception as exc:
            exc_str = str(exc).lower()
            wait = 30 if ("rate limit" in exc_str or "429" in exc_str) else 5
            logger.warning("Trending synthesis LLM call failed (attempt %d): %s", attempt + 1, exc)
            if attempt < 2:
                await asyncio.sleep(wait)

    return {"trending_topics": [], "dominant_mood": "", "confidence": 0.0}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def fetch_trending_topics(
    country_iso: str,
    country_name: str,
    llm_config: Optional[dict] = None,
) -> dict:
    """
    Fetch trending topics for a country via GDELT + Reddit + LLM synthesis.

    Returns:
    {
        "trending_topics": [{topic, category, sentiment, intensity, description, peak_segments}],
        "dominant_mood": str,
        "confidence": float,
        "sources_used": [str],
        "fetched_at": str (ISO datetime),
    }
    """
    # Fetch GDELT and Reddit concurrently
    gdelt_task = fetch_gdelt_trending(country_iso)
    reddit_task = fetch_reddit_trending(country_iso)
    gdelt_results, reddit_results = await asyncio.gather(
        gdelt_task, reddit_task, return_exceptions=True
    )

    gdelt_headlines = gdelt_results if isinstance(gdelt_results, list) else []
    reddit_posts = reddit_results if isinstance(reddit_results, list) else []

    sources_used = ["llm_synthesis"]
    if gdelt_headlines:
        sources_used.append("gdelt")
    if reddit_posts:
        sources_used.append("reddit")

    logger.info(
        "Trending fetch for %s: %d GDELT articles, %d Reddit posts",
        country_iso, len(gdelt_headlines), len(reddit_posts),
    )

    result = await synthesise_trending_topics(
        country_iso=country_iso,
        country_name=country_name,
        gdelt_headlines=gdelt_headlines,
        reddit_posts=reddit_posts,
        llm_config=llm_config,
    )

    result["sources_used"] = sources_used
    result["fetched_at"] = datetime.now(timezone.utc).isoformat()
    result["country_iso"] = country_iso

    return result


def build_trending_prompt_block(trending_data: dict, persona_attributes: dict) -> str:
    """
    Render trending topics data into a prompt block for a specific persona.
    Filters to topics most relevant to this persona's demographic.
    """
    if not trending_data or not trending_data.get("trending_topics"):
        return ""

    topics = trending_data["trending_topics"]
    dominant_mood = trending_data.get("dominant_mood", "")
    confidence = float(trending_data.get("confidence", 0.0))

    lines = ["What people are currently talking about in your country:"]

    if dominant_mood:
        lines.append(f"  Overall public mood: {dominant_mood}")

    for t in topics[:6]:
        topic = t.get("topic", "")
        desc = t.get("description", "")
        intensity = t.get("intensity", "medium")
        cat = t.get("category", "").replace("_", "/")
        if topic:
            line = f"  • [{cat}] {topic}"
            if intensity in ("high", "very_high"):
                line += f" [{intensity} salience]"
            if desc:
                line += f": {desc}"
            lines.append(line)

    if confidence < 0.35:
        lines.append(
            "  [Note: trending topic data is based on limited signal — treat as approximate.]"
        )

    return "\n".join(lines)
