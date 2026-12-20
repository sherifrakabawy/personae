# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
TopicSentimentFetcher: fetches real-time sentiment about a specific survey subject.

This is distinct from ambient sentiment (WorldStateService). Ambient sentiment
captures general population mood. Topic sentiment captures what people think
about the specific thing the survey is about — a product, service, policy, brand,
or public figure — right now.

Fetch pipeline (runs at simulation run creation time):
  1. GDELT news search  — recent articles mentioning the topic by country
  2. Reddit search      — community posts / comments about the topic
  3. LLM synthesis      — structures the above into a SegmentSentiment-shaped object,
                          and fills gaps with training knowledge where signal is thin

All sources are recorded in the output for transparency.
Result is stored as a TopicSentimentSnapshot and attached to the SimulationRun.
"""

import asyncio
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

TOPIC_TYPES = [
    "ride_hailing_service",
    "financial_service",
    "telecoms_service",
    "ecommerce_platform",
    "food_delivery_service",
    "government_policy",
    "public_service",
    "consumer_product",
    "brand",
    "media_platform",
    "healthcare_service",
    "energy_utility",
    "other",
]

# ---------------------------------------------------------------------------
# GDELT topic news fetcher
# ---------------------------------------------------------------------------

async def fetch_gdelt_topic_news(
    topic_name: str,
    country_iso: str,
    days_back: int = 30,
    max_articles: int = 20,
) -> list[dict]:
    """
    Search GDELT for recent news articles mentioning the topic in a country.
    Returns list of {title, url, tone, date} dicts.
    GDELT DOC 2.0 API — free, no key required.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y%m%d%H%M%S")

    # GDELT filters: topic name + country source filter
    query = f'"{topic_name}" sourceloc:{country_iso}'
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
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
            articles = data.get("articles", [])
            return [
                {
                    "title": a.get("title", ""),
                    "url": a.get("url", ""),
                    "tone": a.get("tone", 0.0),   # GDELT tone: negative = negative sentiment
                    "date": a.get("seendate", ""),
                    "source": "gdelt",
                }
                for a in articles
                if a.get("title")
            ]
    except Exception as exc:
        logger.warning("GDELT topic fetch failed for '%s'/%s: %s", topic_name, country_iso, exc)
        return []


# ---------------------------------------------------------------------------
# Reddit topic fetcher
# ---------------------------------------------------------------------------

_COUNTRY_SUBREDDITS: dict[str, list[str]] = {
    "NG": ["Nigeria", "lagos", "naijatech"],
    "KE": ["Kenya", "nairobi"],
    "ZA": ["southafrica", "johannesburg"],
    "US": ["unitedstates", "AskAmericans"],
    "GB": ["unitedkingdom", "AskUK"],
    "IN": ["india", "IndiaSpeaks", "mumbai"],
    "BR": ["brasil", "saopaulo"],
    "DE": ["germany", "de"],
}

_REDDIT_HEADERS = {
    "User-Agent": "Personae/0.1 synthetic-survey-research (contact: research@personae.sh)"
}


async def fetch_reddit_topic_posts(
    topic_name: str,
    country_iso: str,
    days_back: int = 60,
    max_posts: int = 25,
) -> list[dict]:
    """
    Search Reddit for posts mentioning the topic in country-specific subreddits.
    Uses the public Reddit JSON search endpoint — no API key required.
    Returns list of {title, score, num_comments, sentiment_hint, date} dicts.
    """
    subreddits = _COUNTRY_SUBREDDITS.get(country_iso.upper(), [])
    results: list[dict] = []

    async with httpx.AsyncClient(timeout=15.0, headers=_REDDIT_HEADERS) as client:
        for subreddit in subreddits[:3]:   # cap at 3 subreddits
            url = f"https://www.reddit.com/r/{subreddit}/search.json"
            params = {
                "q": topic_name,
                "restrict_sr": "true",
                "sort": "new",
                "limit": max_posts,
                "t": "month" if days_back <= 30 else "year",
            }
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 429:
                    logger.warning("Reddit rate limited for r/%s", subreddit)
                    break
                resp.raise_for_status()
                data = resp.json()
                posts = data.get("data", {}).get("children", [])
                for post in posts:
                    p = post.get("data", {})
                    results.append({
                        "title": p.get("title", ""),
                        "score": p.get("score", 0),
                        "num_comments": p.get("num_comments", 0),
                        "subreddit": subreddit,
                        "url": f"https://reddit.com{p.get('permalink', '')}",
                        "date": datetime.fromtimestamp(
                            p.get("created_utc", 0), tz=timezone.utc
                        ).isoformat(),
                        "source": "reddit",
                    })
            except Exception as exc:
                logger.warning("Reddit fetch failed r/%s '%s': %s", subreddit, topic_name, exc)

    return results


# ---------------------------------------------------------------------------
# LLM synthesis prompt for topic sentiment
# ---------------------------------------------------------------------------

TOPIC_SYNTHESIS_SYSTEM_PROMPT = """\
You are a calibrated market researcher and public opinion analyst. You are NOT \
generating opinions — you are estimating the current public perception of a specific \
product, service, policy, or brand based on provided evidence and your knowledge.

Calibration rules:
1. Ground your estimates in named specific events, complaints, or news where possible.
2. Distinguish segment-level differences — younger vs. older users, urban vs. rural, \
   heavy vs. light users often have distinct views.
3. Set confidence based on signal quality:
   - Direct recent evidence (news + social) → 0.6–0.85
   - Mixed/older evidence → 0.4–0.6
   - Training knowledge only, no recent signal → 0.2–0.4
4. Identify the 3–5 most emotionally charged aspects (positive and negative).
5. Note any recent events that have shifted perception (launches, scandals, strikes, \
   price changes, policy decisions).
"""


def build_topic_synthesis_prompt(
    topic_name: str,
    topic_type: str,
    country_iso: str,
    country_name: str,
    segment_description: str,
    as_of_date: str,
    news_articles: list[dict],
    reddit_posts: list[dict],
    structural_context: Optional[dict] = None,
) -> str:
    lines = [
        f"Subject: {topic_name} ({topic_type})",
        f"Country: {country_name} ({country_iso})",
        f"Segment: {segment_description}",
        f"Date: {as_of_date}",
        "",
    ]

    if structural_context:
        lines.append("Economic backdrop:")
        for k, v in structural_context.items():
            if v is not None:
                lines.append(f"  {k}: {v}")
        lines.append("")

    if news_articles:
        lines.append(f"Recent news signal ({len(news_articles)} articles from GDELT):")
        for a in news_articles[:15]:
            tone = float(a.get("tone", 0))
            tone_label = "positive" if tone > 1 else ("negative" if tone < -1 else "neutral")
            lines.append(f"  [{tone_label}] {a['title']} ({a.get('date', '')[:8]})")
        lines.append("")
    else:
        lines.append("No recent news articles found via GDELT.")
        lines.append("")

    if reddit_posts:
        lines.append(f"Reddit signal ({len(reddit_posts)} posts from country subreddits):")
        for p in reddit_posts[:15]:
            lines.append(
                f"  [{p['subreddit']}] {p['title']} "
                f"(score: {p['score']}, comments: {p['num_comments']})"
            )
        lines.append("")
    else:
        lines.append("No Reddit posts found for this topic/country combination.")
        lines.append("")

    lines += [
        f"Task: Estimate current public perception of '{topic_name}' among "
        f"{segment_description} in {country_name}.",
        "",
        "Return a JSON object with this structure:",
        json.dumps(_topic_response_schema(), indent=2),
        "",
        "Field guidance:",
        "- overall_sentiment: -1.0 (very negative) to +1.0 (very positive)",
        "- key_drivers: list of {aspect, sentiment (-1 to 1), description} — what drives perception",
        "- recent_events: list of {event, impact: positive|negative|mixed, recency: days ago} — named events that shifted perception",
        "- segment_notes: how this specific segment's view differs from the general population (or null)",
        "- narrative: 2–3 sentences with specific named evidence",
        "- confidence: 0.0–1.0 based on signal quality",
        "- sources_used: which of [gdelt, reddit, llm_synthesis] contributed",
    ]

    return "\n".join(lines)


def _topic_response_schema() -> dict:
    return {
        "overall_sentiment": -0.2,
        "key_drivers": [
            {"aspect": "pricing", "sentiment": -0.6, "description": "Users report unpredictable surge pricing"},
            {"aspect": "app_reliability", "sentiment": 0.3, "description": "App generally works well"},
        ],
        "recent_events": [
            {"event": "Driver strike in Lagos, Feb 2026", "impact": "negative", "recency_days": 45}
        ],
        "segment_notes": "Younger users are more price-sensitive; older users prioritise safety.",
        "narrative": "Descriptive summary with named evidence.",
        "confidence": 0.55,
        "sources_used": ["gdelt", "llm_synthesis"],
    }


# ---------------------------------------------------------------------------
# Main fetcher
# ---------------------------------------------------------------------------

async def fetch_topic_sentiment(
    topic_name: str,
    topic_type: str,
    country_iso: str,
    country_name: str,
    segment_key: str,
    segment_description: str,
    llm_config: Optional[dict] = None,
    structural_context: Optional[dict] = None,
    as_of_date: Optional[str] = None,
) -> dict:
    """
    Fetch real-time sentiment about a specific topic for a country/segment pair.

    Runs GDELT + Reddit fetches concurrently, then synthesises with LLM.
    Returns a dict matching the topic sentiment schema.
    """
    import litellm

    if as_of_date is None:
        as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    config = llm_config or {"model": "gpt-4o-mini"}
    model = config.get("model", "gpt-4o-mini")

    # Fetch news and social signal concurrently
    news_task = fetch_gdelt_topic_news(topic_name, country_iso)
    reddit_task = fetch_reddit_topic_posts(topic_name, country_iso)
    news_articles, reddit_posts = await asyncio.gather(news_task, reddit_task)

    sources_used = ["llm_synthesis"]
    if news_articles:
        sources_used.append("gdelt")
    if reddit_posts:
        sources_used.append("reddit")

    logger.info(
        "Topic sentiment fetch: '%s' in %s/%s — %d news, %d reddit posts",
        topic_name, country_iso, segment_key,
        len(news_articles), len(reddit_posts),
    )

    user_prompt = build_topic_synthesis_prompt(
        topic_name=topic_name,
        topic_type=topic_type,
        country_iso=country_iso,
        country_name=country_name,
        segment_description=segment_description,
        as_of_date=as_of_date,
        news_articles=news_articles,
        reddit_posts=reddit_posts,
        structural_context=structural_context,
    )

    messages = [
        {"role": "system", "content": TOPIC_SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=1024,
        )
        raw = json.loads(response.choices[0].message.content or "{}")
    except Exception as exc:
        logger.error("LLM topic synthesis failed for '%s'/%s: %s", topic_name, country_iso, exc)
        raw = {}

    return _normalise_topic_response(
        raw=raw,
        topic_name=topic_name,
        topic_type=topic_type,
        segment_key=segment_key,
        segment_description=segment_description,
        country_iso=country_iso,
        news_articles=news_articles,
        reddit_posts=reddit_posts,
        sources_used=sources_used,
        as_of_date=as_of_date,
    )


def _normalise_topic_response(
    raw: dict,
    topic_name: str,
    topic_type: str,
    segment_key: str,
    segment_description: str,
    country_iso: str,
    news_articles: list,
    reddit_posts: list,
    sources_used: list,
    as_of_date: str,
) -> dict:
    def clamp(v, lo=-1.0, hi=1.0):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return 0.0

    # Key drivers
    key_drivers = []
    for d in raw.get("key_drivers", []):
        if isinstance(d, dict) and d.get("aspect"):
            key_drivers.append({
                "aspect": str(d["aspect"]),
                "sentiment": clamp(d.get("sentiment", 0)),
                "description": str(d.get("description", "")),
            })

    # Recent events
    recent_events = []
    for e in raw.get("recent_events", []):
        if isinstance(e, dict) and e.get("event"):
            impact = e.get("impact", "mixed")
            if impact not in ("positive", "negative", "mixed"):
                impact = "mixed"
            recent_events.append({
                "event": str(e["event"]),
                "impact": impact,
                "recency_days": int(e.get("recency_days", 0)),
            })

    return {
        "topic_name": topic_name,
        "topic_type": topic_type,
        "country_iso": country_iso,
        "segment_key": segment_key,
        "segment_description": segment_description,
        "overall_sentiment": clamp(raw.get("overall_sentiment", 0.0)),
        "key_drivers": key_drivers,
        "recent_events": recent_events,
        "segment_notes": raw.get("segment_notes"),
        "narrative": str(raw.get("narrative", "No narrative available.")),
        "confidence": max(0.0, min(1.0, float(raw.get("confidence", 0.3)))),
        "sources_used": sources_used,
        "raw_signal_counts": {
            "gdelt_articles": len(news_articles),
            "reddit_posts": len(reddit_posts),
        },
        "fetched_at": as_of_date,
    }


# ---------------------------------------------------------------------------
# Batch: fetch for all standard segments in a country
# ---------------------------------------------------------------------------

async def fetch_topic_sentiment_for_country(
    topic_name: str,
    topic_type: str,
    country_iso: str,
    country_name: str,
    structural_context: Optional[dict] = None,
    llm_config: Optional[dict] = None,
    segments: Optional[list[tuple[str, str, str]]] = None,
) -> dict[str, dict]:
    """
    Fetch topic sentiment for all standard segments in a country.
    Returns dict keyed by segment_key.

    News/Reddit fetches are shared across segments (fetched once).
    Only the LLM synthesis step is per-segment.
    """
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parents[3]))
    from packages.wss.fetchers.llm_synthesis import STANDARD_SEGMENTS

    as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    target_segments = segments or STANDARD_SEGMENTS

    # Fetch news/social ONCE for the country — shared across segments
    logger.info("Fetching real-time signal for '%s' in %s...", topic_name, country_iso)
    news_articles, reddit_posts = await asyncio.gather(
        fetch_gdelt_topic_news(topic_name, country_iso),
        fetch_reddit_topic_posts(topic_name, country_iso),
    )
    logger.info(
        "Signal fetched: %d news articles, %d Reddit posts",
        len(news_articles), len(reddit_posts),
    )

    sources_used = ["llm_synthesis"]
    if news_articles:
        sources_used.append("gdelt")
    if reddit_posts:
        sources_used.append("reddit")

    import litellm
    config = llm_config or {"model": "gpt-4o-mini"}
    model = config.get("model", "gpt-4o-mini")

    async def synthesise_segment(residence, age_band, description):
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parents[3]))
        from packages.wss.fetchers.llm_synthesis import build_segment_key
        key = build_segment_key(residence, age_band)

        user_prompt = build_topic_synthesis_prompt(
            topic_name=topic_name,
            topic_type=topic_type,
            country_iso=country_iso,
            country_name=country_name,
            segment_description=description,
            as_of_date=as_of_date,
            news_articles=news_articles,
            reddit_posts=reddit_posts,
            structural_context=structural_context,
        )
        messages = [
            {"role": "system", "content": TOPIC_SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = await litellm.acompletion(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=1024,
            )
            raw = json.loads(response.choices[0].message.content or "{}")
        except Exception as exc:
            logger.error("Topic synthesis failed %s/%s: %s", key, country_iso, exc)
            raw = {}

        result = _normalise_topic_response(
            raw=raw,
            topic_name=topic_name,
            topic_type=topic_type,
            segment_key=key,
            segment_description=description,
            country_iso=country_iso,
            news_articles=news_articles,
            reddit_posts=reddit_posts,
            sources_used=list(sources_used),
            as_of_date=as_of_date,
        )
        return key, result

    results = await asyncio.gather(
        *[synthesise_segment(r, a, d) for r, a, d in target_segments],
        return_exceptions=True,
    )

    output: dict[str, dict] = {}
    for item in results:
        if isinstance(item, Exception):
            logger.error("Segment topic synthesis failed: %s", item)
            continue
        key, sentiment = item
        output[key] = sentiment

    return output
