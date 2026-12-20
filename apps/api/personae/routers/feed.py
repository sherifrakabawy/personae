# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Feed router — social network post feed.

Endpoints:
    POST /feed/posts                        create a post (persona or real user)
    GET  /feed                              list posts, newest first, with reaction counts
    GET  /feed/posts/{id}                   single post with full reaction detail
    POST /feed/posts/{id}/reactions/generate  trigger LLM reactions from sampled personas
"""
import asyncio
import json
import logging
import os
import pathlib
import random
import sys
from collections import Counter
from datetime import datetime
from typing import AsyncIterator, Optional
from uuid import UUID

import litellm
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from personae.db.session import get_session
from personae.db.models import FeedPost, FeedReaction, SocialPersona, SocialEdge

_monorepo = pathlib.Path(__file__).parents[4]
if str(_monorepo) not in sys.path:
    sys.path.insert(0, str(_monorepo))

from packages.persona_core.schema    import PersonaProfile, FacebookProfile
from packages.persona_core.voice     import build_comment_prompt, build_reply_prompt
from packages.persona_core.social    import social_distance, reply_stance
from packages.persona_core.register  import load_register
from packages.topic_pool.pool        import get_pool
from packages.topic_pool.schema      import Topic as PoolTopic
from packages.persona_core.social_graph import build_graph

# ── Deep persona RAG (M2) ──────────────────────────────────────────────────────
# Lazy-loaded singleton — initialised on first use, shared across requests.
_deep_rag = None
_deep_persona_cache: dict[str, object] = {}   # deep_persona_id → DeepPersona
_daily_digest_cache: dict[str, object] = {}    # date_str → built DailyDigestComposer
_timeline_store = None                         # M4 timeline store singleton
_persona_memory_cache: dict[str, object] = {}  # persona_id → PersonaMemory


def _get_persona_memory(persona_id: str, persona_name: str = ""):
    """Get or create a PersonaMemory for timeline-aware responses."""
    global _timeline_store
    if persona_id in _persona_memory_cache:
        return _persona_memory_cache[persona_id]
    try:
        from packages.timeline.memory import PersonaMemory
        from packages.timeline.store import TimelineStore
        if _timeline_store is None:
            _timeline_store = TimelineStore(_monorepo / "output" / "timeline")
        mem = PersonaMemory(
            persona_id=persona_id,
            persona_name=persona_name,
            timeline_store=_timeline_store,
            memory_dir=_monorepo / "output" / "memory",
        )
        _persona_memory_cache[persona_id] = mem
        return mem
    except Exception as exc:
        logger.debug("PersonaMemory init failed for %s: %s", persona_id[:8], exc)
        return None


def _get_timeline_context(persona_id: str, persona_name: str = "", query: str = "") -> str:
    """
    Get timeline-aware world context for a persona.

    Combines:
      - Today's emotional state and personal events
      - Recent week's significant events
      - Memory recall if query matches known events
    """
    mem = _get_persona_memory(persona_id, persona_name)
    if not mem:
        return ""

    parts = []

    # Current state + recent history
    world_ctx = mem.to_world_context()
    if world_ctx:
        parts.append(world_ctx)

    # Memory recall for conversation-specific queries
    if query:
        recall = mem.recall(query)
        if recall:
            parts.append(recall)

    return "\n\n".join(parts)

def _get_rag():
    global _deep_rag
    if _deep_rag is None:
        try:
            from packages.deep_persona.persona.rag import PersonaRAG
            _deep_rag = PersonaRAG()
            logger.info("Deep persona RAG initialised: %s", _deep_rag.stats())
        except Exception as exc:
            logger.warning("RAG init failed — falling back to classic voice: %s", exc)
    return _deep_rag

def _extract_name_from_identity(identity_text: str) -> str:
    """Extract name from identity section text."""
    import re
    # Pattern: **Name:** Foo Bar
    m = re.search(r'\*\*Name:\*\*\s*(.+)', identity_text)
    if m:
        return m.group(1).strip()
    # Pattern: **Foo Bar**, 34 years old
    m = re.search(r'\*\*([^*]+)\*\*,?\s+\d+\s+years?\s+old', identity_text)
    if m:
        return m.group(1).strip()
    return ""

def _persona_emoji_bias(deep) -> dict[str, float]:
    """
    Return per-emoji multipliers to blend with the register base weights.
    Derived purely from structured DeepPersona fields — no LLM call.
    """
    bias = {"like": 1.0, "love": 1.0, "haha": 1.0, "wow": 1.0, "sad": 1.0, "angry": 1.0}

    # Political orientation
    pol = (deep.political_orientation or "").lower()
    if any(w in pol for w in ("conservative", "islamist", "traditional", "salafi")):
        bias["angry"] *= 1.5
        bias["haha"]  *= 0.6
        bias["love"]  *= 1.2
    elif any(w in pol for w in ("liberal", "secular", "leftist", "progressive")):
        bias["haha"]  *= 1.4
        bias["angry"] *= 1.2
        bias["wow"]   *= 1.2

    # Religion
    rel = (deep.religion or "").lower()
    if "christian" in rel or "coptic" in rel:
        bias["love"]  *= 1.4   # warm reactions
        bias["angry"] *= 1.2
    elif "muslim" in rel:
        bias["love"]  *= 1.1

    # Trust in state / army
    trust = (deep.trust_in_army or "").lower()
    if any(w in trust for w in ("high", "strong", "full")):
        bias["angry"] *= 0.6   # suppressed public anger
        bias["like"]  *= 1.3
    elif any(w in trust for w in ("low", "distrust", "none", "weak")):
        bias["angry"] *= 1.6
        bias["sad"]   *= 1.4

    # Emotional profile: keyword scan on Arabic text
    ep = (deep.emotional_profile.text if deep.emotional_profile else "").lower()
    if any(w in ep for w in ("غضب", "يغضب", "يعصب", "عصبي", "بيتعصب")):
        bias["angry"] *= 1.4
        bias["sad"]   *= 1.2
    if any(w in ep for w in ("يضحك", "فكاهة", "طريف", "ساخر", "هزار")):
        bias["haha"]  *= 1.5
    if any(w in ep for w in ("يحب", "عاطفي", "حنين", "مشاعر", "رومانسي")):
        bias["love"]  *= 1.5
        bias["sad"]   *= 1.3
    if any(w in ep for w in ("قلق", "خايف", "يخاف", "يقلق")):
        bias["sad"]   *= 1.3
        bias["wow"]   *= 1.2

    # Wealth tier — lower wealth correlates with economic frustration
    tier = (deep.wealth_tier or "").lower()
    if "lower" in tier or "poor" in tier:
        bias["sad"]   *= 1.4
        bias["angry"] *= 1.3
        bias["haha"]  *= 0.8
    elif "upper" in tier or "high" in tier:
        bias["haha"]  *= 1.2
        bias["wow"]   *= 1.3
        bias["angry"] *= 0.8

    return bias


async def _get_digest_composer():
    """Get or build today's cached DailyDigestComposer."""
    from datetime import date
    today = date.today().isoformat()
    if today in _daily_digest_cache:
        return _daily_digest_cache[today]
    try:
        from packages.world_feed.daily_digest import DailyDigestComposer
        composer = DailyDigestComposer()
        await composer.build()
        _daily_digest_cache.clear()  # only keep today
        _daily_digest_cache[today] = composer
        logger.info("Daily digest composer built and cached for %s", today)
        return composer
    except Exception as exc:
        logger.debug("World feed unavailable: %s", exc)
        return None


def _get_deep_persona(deep_persona_id: str, fallback_name: str = ""):
    """Load and cache a DeepPersona by ID."""
    if deep_persona_id in _deep_persona_cache:
        return _deep_persona_cache[deep_persona_id]
    try:
        import glob as _glob
        from packages.deep_persona.persona.schema import DeepPersona
        search_dirs = [
            _monorepo / "output" / "personas_100",
            _monorepo / "output" / "pilot_personas" / "mixed",
        ]
        for search_dir in search_dirs:
            for f in _glob.glob(str(search_dir / "**/*.json"), recursive=True):
                p = DeepPersona.from_json(open(f, encoding="utf-8").read())
                if p.persona_id == deep_persona_id and p.total_tokens() > 0:
                    if not p.name:
                        if p.identity:
                            p.name = _extract_name_from_identity(p.identity.text)
                        if not p.name:
                            p.name = fallback_name
                    _deep_persona_cache[deep_persona_id] = p
                    return p
    except Exception as exc:
        logger.warning("DeepPersona load failed for %s: %s", deep_persona_id, exc)
    return None

litellm.drop_params = True
logger = logging.getLogger(__name__)
router = APIRouter()

_API_KEY = (
    os.environ.get("ANTHROPIC_API_KEY")
    or os.environ.get("CUSTOM_LLM_API_KEY")
    or ""
)

# ── CAMeL Tools dialect gate (optional external service, see DIALECT_SERVICE_URL) ───────────────────────
_DIALECT_SERVICE_URL = os.environ.get(
    "DIALECT_SERVICE_URL", "http://localhost:7000"
)
_DIALECT_GATE_ENABLED = True   # set False to bypass

def _normalize_arabic(text: str) -> str:
    """Normalize Arabic text before dialect scoring — strip diacritics and normalize alef forms."""
    import re
    # Remove diacritics (harakat)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Normalize alef variants → bare alef
    text = re.sub(r'[إأآٱ]', 'ا', text)
    # Normalize teh marbuta
    text = text.replace('ة', 'ه')
    # Normalize yeh variants
    text = re.sub(r'[ىي]', 'ي', text)
    return text.strip()

async def _dialect_score(text: str) -> Optional[str]:
    """Return the top dialect label from CAMeL service, or None if unreachable."""
    try:
        async with asyncio.timeout(3.0):
            import aiohttp
            normalized = _normalize_arabic(text)
            async with aiohttp.ClientSession() as s:
                async with s.post(
                    f"{_DIALECT_SERVICE_URL}/score",
                    json={"texts": [normalized]},
                ) as resp:
                    data = await resp.json()
            return data[0]["top"]
    except Exception as exc:
        logger.debug("Dialect gate unreachable: %s", exc)
        return None  # fail open

async def _is_egyptian(text: str) -> bool:
    """Return True if CAMeL rates the text as any dialect (not MSA)."""
    if not _DIALECT_GATE_ENABLED or not text:
        return True
    top = await _dialect_score(text)
    if top is None:
        return True  # service unreachable — fail open
    passed = top != "MSA"
    if not passed:
        logger.debug("Dialect gate: top=MSA — FAIL")
    return passed

_REACTION_MODEL   = "claude-sonnet-4-6"
_REACT_RATE       = 1.00  # all personas react
_COMMENT_RATE     = 1.00  # all personas comment
_MAX_REACTORS     = 200   # cap personas sampled per post for cost control
_MAX_LLM_COMMENTS = 30    # LLM calls per post
_MAX_LLM_REPLIES  = 20    # reply-thread LLM calls per post
_REPLY_RATE       = 1.00  # all comments get at least one reply
_MEME_RATE        = 0.0   # disabled — memes in comments were irrelevant
_POST_IMAGE_RATE  = 0.50  # 50% of persona posts include a relevant image

# Egyptian / Arab culturally-grounded meme templates.
# Mix of:
#   - custom: uses memegen.link custom background with Egyptian cultural images
#   - builtin: uses standard memegen.link templates
#
# Each entry: (type, id_or_bg_url, name, topic_tags, typical_use)
#   type = "custom" → id_or_bg_url is a background image URL
#   type = "builtin" → id_or_bg_url is a memegen.link template id
#
# topic_tags: keywords that help the LLM pick the right one for the post topic.

_MEME_TEMPLATES = [
    # ── Egyptian cultural backgrounds ────────────────────────────────────────
    ("custom",
     "https://i.imgur.com/7GmxIJQ.jpg",   # Cartoon Egyptian man shrugging "ايه اللي بيحصل"
     "ايه اللي بيحصل",
     "confusion, unexpected news, prices, politics",
     "top=reaction to news, bottom=absurd reality. Use for: surprising/bad news"),

    ("custom",
     "https://i.imgur.com/6UuGcLX.jpg",   # Egyptian man with hands raised "ربنا يستر"
     "ربنا يستر",
     "fear, anxiety, future, economy, prices",
     "top=scary situation, bottom=inevitable bad outcome. Use for: economic fear, uncertainty"),

    ("custom",
     "https://i.imgur.com/k0VqhUr.jpg",   # Crying man with onion "بكي على حالنا"
     "بكي على حالنا",
     "sadness, resignation, hardship, poverty, prices",
     "top=cause of sadness, bottom=reaction. Use for: economic pain, loss"),

    ("custom",
     "https://i.imgur.com/nMhkNXV.jpg",   # Man with calculator "بحسب"
     "بحسب",
     "math, calculations, budget, salary, bills",
     "top=what I need to buy, bottom=what my salary says. Use for: price calculations, budgeting"),

    ("custom",
     "https://i.imgur.com/RwGwGFW.jpg",   # Egyptian man on phone looking confused "مش فاهم"
     "مش فاهم",
     "confusion, official statements, government, contradictions",
     "top=what they say officially, bottom=street reality. Use for: official vs real life contrast"),

    # ── Universal memes with Egyptian context ────────────────────────────────
    ("builtin", "drake",
     "نعم/لا (Drake)",
     "preferences, choices, irony, bad priorities",
     "top=reject sensible option, bottom=accept absurd Egyptian solution. Use for: wrong priorities"),

    ("builtin", "fine",
     "كله تمام (This is Fine)",
     "denial, crisis, economy, inflation, burning, chaos",
     "top=everything going wrong, bottom=pretending it's fine. Use for: economic crisis, resignation"),

    ("builtin", "gb",
     "تفكير متطور (Galaxy Brain)",
     "logic, twisted reasoning, government decisions, conspiracy",
     "top=simple problem, bottom=insane Egyptian logic conclusion. Use for: absurd escalation"),

    ("builtin", "cryingfloor",
     "على الارض (Crying on Floor)",
     "sadness, bills, salary, rent, prices, overwhelm",
     "top=what caused breakdown, bottom=empty or the amount in EGP. Use for: financial distress"),

    ("builtin", "db",
     "صاحب مشتت (Distracted Boyfriend)",
     "ignoring important thing, bad priorities, government, attention",
     "top=label on girlfriend (what's being ignored), bottom=label on other woman (distraction). Use for: wrong priorities"),

    ("builtin", "aag",
     "فضائيين (Ancient Aliens)",
     "inexplicable, supernatural, impossible to explain",
     "top=statement of impossible situation, bottom=only explanation is aliens/magic. Use for: absurd situations"),

    ("builtin", "success",
     "نجاح صغير (Success Kid)",
     "small win, tiny victory, survival, managed to afford something",
     "top=impossible challenge succeeded, bottom=tiny win. Use for: surviving despite everything"),
]


# ── Request / response models ─────────────────────────────────────────────────

class CreatePostRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    platform: str = Field("facebook")
    topic_tag: Optional[str] = None
    image_url: Optional[str] = None
    image_description: Optional[str] = None   # overrides auto-analysis if provided
    # If None → posted by the real user
    author_persona_id: Optional[UUID] = None
    author_label: Optional[str] = Field(None, description="Display name when posting as real user")
    # If true, immediately kick off reaction generation in the background
    trigger_reactions: bool = Field(False)


class GenerateReactionsRequest(BaseModel):
    n_personas: int = Field(100, ge=1, le=_MAX_REACTORS,
                            description="How many personas to sample reactions from")
    seed: int = Field(42)
    model: str = Field(_REACTION_MODEL)


class ReactionSummary(BaseModel):
    like: int = 0
    love: int = 0
    haha: int = 0
    wow: int = 0
    sad: int = 0
    angry: int = 0
    total: int = 0


class CommentPreview(BaseModel):
    reaction_id: Optional[UUID] = None
    persona_id: UUID
    display_name: Optional[str]    # full_name_ar if profile exists, else demographic string
    age: str
    gender: str
    residence: str
    wealth_tier: str
    text: str
    meme_url: Optional[str] = None
    replies: list["CommentPreview"] = Field(default_factory=list)

CommentPreview.model_rebuild()


class FeedPostRead(BaseModel):
    id: UUID
    author_persona_id: Optional[UUID]
    author_label: Optional[str]
    author_display_name: Optional[str]   # from facebook_profile if available
    # Denormalised author demographics for the UI (avoids extra round-trips)
    author_age: Optional[str] = None
    author_gender: Optional[str] = None
    author_residence: Optional[str] = None
    author_wealth_tier: Optional[str] = None
    text: str
    platform: str
    topic_tag: Optional[str]
    image_url: Optional[str] = None
    image_description: Optional[str]
    reactions_status: str
    reactions: ReactionSummary
    comments: list[CommentPreview]
    created_at: str
    # Poll fields
    poll_options: Optional[dict[str, str]] = None
    poll_results: Optional[dict] = None

    model_config = {"from_attributes": True}


class CreatePollRequest(BaseModel):
    question: str = Field(..., description="The poll question")
    options: dict[str, str] = Field(..., description='Options map, e.g. {"A": "Toyota", "B": "Nissan"}')
    topic_tag: Optional[str] = None
    fetch_market_context: bool = Field(True, description="Auto-fetch current market data for this topic")
    trigger_voting: bool = Field(True, description="Auto-trigger persona voting")
    n_voters: int = Field(50, ge=1, le=200)
    seed: int = 42
    model: str = "claude-sonnet-4-6"


class PollResultsResponse(BaseModel):
    post_id: UUID
    question: str
    options: dict[str, str]
    total_votes: int
    results: dict[str, int]
    results_pct: dict[str, float]
    by_gender: dict[str, dict[str, int]]
    by_age: dict[str, dict[str, int]]
    by_wealth_tier: dict[str, dict[str, int]]
    voter_comments: list[CommentPreview]


class DemographicSlice(BaseModel):
    label: str
    count: int
    pct: float


class EmojiBreakdown(BaseModel):
    emoji: str
    count: int
    pct: float


class ReactionBreakdown(BaseModel):
    post_id: UUID
    total_reactions: int
    total_comments: int
    private_sentiment: dict[str, int]           # positive/neutral/negative counts
    by_emoji: list[EmojiBreakdown]
    by_age: dict[str, list[DemographicSlice]]   # emoji → age slices
    by_gender: dict[str, list[DemographicSlice]]
    by_residence: dict[str, list[DemographicSlice]]
    by_wealth_tier: dict[str, list[DemographicSlice]]
    top_commenters: list[CommentPreview]         # all comments, not just preview


class FeedPage(BaseModel):
    total: int
    offset: int
    limit: int
    posts: list[FeedPostRead]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_to_persona_profile(row: SocialPersona) -> PersonaProfile:
    return PersonaProfile(
        id          = row.seed,   # use seed as unique integer ID for comment_map keying
        seed        = row.seed,
        age         = row.age,
        gender      = row.gender,
        residence   = row.residence,
        education   = row.education,
        wealth_tier = row.wealth_tier,
        country     = row.country,
        city        = row.city,
        marital_status = row.marital_status,
        occupation  = row.occupation,
    )


def _display_name(row: SocialPersona) -> Optional[str]:
    if getattr(row, "deep_persona_name", None):
        return row.deep_persona_name
    if row.facebook_profile:
        return row.facebook_profile.get("full_name_ar") or row.facebook_profile.get("full_name_en")
    return f"{row.age} {row.gender}, {row.residence}"


async def _build_post_read(
    post: FeedPost,
    session: AsyncSession,
    comment_limit: int = 10,
) -> FeedPostRead:
    """Assemble a FeedPostRead with aggregated reactions and comment previews."""
    stmt = select(FeedReaction).where(FeedReaction.post_id == post.id)
    reactions = (await session.execute(stmt)).scalars().all()

    counts = Counter(r.emoji for r in reactions)
    reaction_summary = ReactionSummary(
        like   = counts.get("like",  0),
        love   = counts.get("love",  0),
        haha   = counts.get("haha",  0),
        wow    = counts.get("wow",   0),
        sad    = counts.get("sad",   0),
        angry  = counts.get("angry", 0),
        total  = sum(1 for r in reactions if r.emoji != "none"),
    )

    # Comments — top-level only (parent_reaction_id is None), then attach replies
    top_comment_rows = [r for r in reactions if r.comment_text and r.parent_reaction_id is None][:comment_limit]
    all_reply_rows   = [r for r in reactions if r.comment_text and r.parent_reaction_id is not None]

    async def _to_preview(r, replies=None) -> Optional[CommentPreview]:
        persona_row = await session.get(SocialPersona, r.persona_id)
        if not persona_row:
            return None
        return CommentPreview(
            reaction_id  = r.id,
            persona_id   = r.persona_id,
            display_name = _display_name(persona_row),
            age          = persona_row.age,
            gender       = persona_row.gender,
            residence    = persona_row.residence,
            wealth_tier  = persona_row.wealth_tier,
            text         = r.comment_text,
            meme_url     = r.meme_url,
            replies      = replies or [],
        )

    # Build reply lookup: parent_reaction_id → list of reply rows
    replies_by_parent: dict = {}
    for rr in all_reply_rows:
        replies_by_parent.setdefault(rr.parent_reaction_id, []).append(rr)

    comments: list[CommentPreview] = []
    for r in top_comment_rows:
        child_rows = replies_by_parent.get(r.id, [])
        child_previews = [p for p in [await _to_preview(cr) for cr in child_rows] if p]
        preview = await _to_preview(r, replies=child_previews)
        if preview:
            comments.append(preview)

    author_row = None
    if post.author_persona_id:
        author_row = await session.get(SocialPersona, post.author_persona_id)

    # Poll results (if this is a poll)
    poll_results_data = None
    if post.poll_options:
        poll_votes = [r for r in reactions if r.emoji and r.emoji.startswith("poll_")]
        vote_counts = Counter(r.emoji.replace("poll_", "") for r in poll_votes)
        total_votes = sum(vote_counts.values())
        poll_results_data = {
            "total_votes": total_votes,
            "results": dict(vote_counts),
            "results_pct": {k: round(100 * v / total_votes, 1) if total_votes else 0
                           for k, v in vote_counts.items()},
        }

    return FeedPostRead(
        id                  = post.id,
        author_persona_id   = post.author_persona_id,
        author_label        = post.author_label,
        author_display_name = _display_name(author_row) if author_row else post.author_label,
        author_age          = author_row.age          if author_row else None,
        author_gender       = author_row.gender        if author_row else None,
        author_residence    = author_row.residence     if author_row else None,
        author_wealth_tier  = author_row.wealth_tier   if author_row else None,
        text                = post.text,
        platform            = post.platform,
        topic_tag           = post.topic_tag,
        image_url           = post.image_url,
        image_description   = post.image_description,
        reactions_status    = post.reactions_status,
        reactions           = reaction_summary,
        comments            = comments,
        created_at          = post.created_at.isoformat(),
        poll_options         = post.poll_options,
        poll_results         = poll_results_data,
    )


_VISION_MODEL = "claude-sonnet-4-6"
_VISION_PROMPT = (
    "Analyze this image for an Egyptian social media context.\n"
    "1. IDENTITY: If this shows a real person, try hard to identify who they are — "
    "celebrity, athlete, politician, actor, singer, public figure. "
    "State your best guess even if not certain (e.g. 'This appears to be [Name], Egyptian actor known for...'). "
    "If Egyptian or Arab, mention their nationality and what they are known for.\n"
    "2. DESCRIPTION: Physical appearance, expression, setting, clothing.\n"
    "3. CONTEXT: What is happening, what occasion or event this might be from.\n"
    "4. TEXT: Any visible text, logos, captions.\n"
    "Write in English, 3-5 sentences. Be specific — vague descriptions like "
    "'a young man' are not useful if you can identify who it is."
)


async def _reverse_image_search(image_url: str) -> Optional[str]:
    """
    Try to extract identity hints from an image URL without external API calls.

    Strategy 1: Parse the URL filename — Wikipedia, Getty, and most image hosts
    encode the subject's name in the filename (e.g. Amr_Diab_2013.jpg).

    Strategy 2: For Wikipedia URLs, extract the article title from the path.

    Returns a human-readable hint like "Amr Diab" or None.
    """
    import re
    from urllib.parse import urlparse, unquote

    if image_url.startswith("data:"):
        return None

    try:
        parsed = urlparse(image_url)
        path = unquote(parsed.path)

        # Wikipedia: extract from path like /wikipedia/en/thumb/a/a9/Amr_Diab_2013.jpg/...
        wiki_match = re.search(r'/wikipedia/[^/]+(?:/thumb)?/[^/]+/[^/]+/([^/]+?)(?:\.\w+)?(?:/|$)', path)
        if wiki_match:
            raw = wiki_match.group(1)
            # Strip dimension prefix like "440px-"
            raw = re.sub(r'^\d+px-', '', raw)
            # Replace underscores/hyphens, remove year patterns and trailing noise
            name = re.sub(r'[_-]', ' ', raw)
            name = re.sub(r'\s+\d{4}\b.*', '', name).strip()
            if len(name) > 3:
                logger.info("URL-extracted identity hint: %s", name)
                return name

        # General: take the filename, strip extension, clean it up
        filename = path.rstrip('/').split('/')[-1]
        filename = re.sub(r'\.\w{2,5}$', '', filename)   # strip extension
        filename = re.sub(r'^\d+px-', '', filename)       # strip dimension prefix
        filename = re.sub(r'[_-]', ' ', filename)
        filename = re.sub(r'\s+\d{4}\b.*', '', filename).strip()  # strip year suffix

        # Only return if it looks like a name (2+ words, mostly letters)
        if len(filename) > 5 and re.search(r'[a-zA-Z\u0600-\u06FF]', filename):
            words = filename.split()
            if 2 <= len(words) <= 5:
                logger.info("Filename identity hint: %s", filename)
                return filename

    except Exception as exc:
        logger.debug("URL identity extraction failed: %s", exc)

    return None


async def _analyze_image(image_url: str) -> Optional[str]:
    """
    Analyze an image URL:
    1. Try reverse image search to get identity hints (free, no API key).
    2. Pass hints + image to vision model for full description.
    """
    # Step 1: try to identify who/what is in the image
    identity_hint = await _reverse_image_search(image_url)

    # Step 2: build vision prompt, enriched with identity hint if found
    # Reject webpage URLs — must end with an image extension or be a data URL
    if not image_url.startswith("data:"):
        from urllib.parse import urlparse
        path = urlparse(image_url).path.lower().split("?")[0]
        image_exts = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif", ".bmp")
        if not any(path.endswith(ext) for ext in image_exts):
            # Try a HEAD request to check Content-Type
            try:
                import httpx as _hx
                async with _hx.AsyncClient(timeout=5, follow_redirects=True) as _c:
                    head = await _c.head(image_url)
                    ct = head.headers.get("content-type", "")
                    if not ct.startswith("image/"):
                        logger.warning("URL is not a direct image (Content-Type: %s): %s", ct, image_url)
                        return f"[URL appears to be a webpage, not a direct image URL. No image analysis available.]"
            except Exception:
                pass  # if HEAD fails, try anyway

    if identity_hint:
        vision_prompt = (
            f"Reverse image search suggests this image may show: {identity_hint}\n\n"
            "Using this as context, describe the image for an Egyptian social media audience:\n"
            "- Confirm or correct the identity if you can\n"
            "- Describe their appearance, expression, setting\n"
            "- Mention what they are known for in Egypt/Arab world if relevant\n"
            "- Note any visible text or logos\n"
            "Write in English, 3-5 sentences. Be specific and useful for generating authentic reactions."
        )
    else:
        vision_prompt = _VISION_PROMPT

    try:
        resp = await litellm.acompletion(
            model=_VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": vision_prompt},
                ],
            }],
            max_tokens=300,
            api_key=_API_KEY,
        )
        return (resp.choices[0].message.content or "").strip() or None
    except Exception as exc:
        logger.warning("Image analysis failed for %s: %s", image_url, exc)
        return None


def _meme_encode(text: str) -> str:
    """Encode text for memegen.link URL path segments."""
    import urllib.parse
    if not text:
        return "_"
    text = text.replace("_", "__").replace("-", "--").replace(" ", "_")
    return urllib.parse.quote(text, safe="_-")


async def _find_topic_image(topic: str) -> Optional[str]:
    """
    Find a relevant image for a post topic using DDG Image API.

    No LLM call needed — searches the Arabic topic directly.
    Returns the first relevant image URL.
    """
    if not topic:
        return None

    import httpx

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Step 1: get vqd token from DDG
            resp = await client.get(
                "https://duckduckgo.com/",
                params={"q": topic},
                headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            )
            import re
            vqd_match = re.search(r'vqd="([^"]+)"', resp.text)
            if not vqd_match:
                vqd_match = re.search(r'vqd=([a-zA-Z0-9_-]+)', resp.text)
            if not vqd_match:
                return None
            token = vqd_match.group(1)

            # Step 2: DDG image search API
            img_resp = await client.get(
                "https://duckduckgo.com/i.js",
                params={"q": topic, "vqd": token, "o": "json", "p": "1", "f": ",,,,,"},
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": "https://duckduckgo.com/",
                },
            )
            if img_resp.status_code != 200:
                return None

            results = img_resp.json().get("results", [])
            if not results:
                return None

            # Pick first image that looks like a real photo (not an icon/logo)
            for r in results[:5]:
                url = r.get("image", "")
                width = r.get("width", 0)
                height = r.get("height", 0)
                # Skip tiny images (icons, logos)
                if width and height and (width < 200 or height < 150):
                    continue
                if url and url.startswith("http"):
                    return url

            # Fallback: first result
            return results[0].get("image", "") if results else None

    except Exception as exc:
        logger.debug("Image search failed for '%s': %s", topic[:40], exc)

    return None


async def _generate_meme(
    post_text: str,
    comment_text: str,
    persona_seed: int,
    country: str = "eg",
) -> Optional[str]:
    """
    Generate a meme URL for a comment.

    Strategy (in order):
    1. Query the meme library for a real meme matching the post topic.
       Use the library meme as a custom background for memegen.link with
       LLM-generated Egyptian caption text.
    2. Fall back to built-in memegen.link template if library is empty or fails.
    """
    import re as _re
    from personae.db.session import get_session_context
    from personae.meme_library import store as meme_store

    # ------------------------------------------------------------------ #
    # Step 1 — try meme library
    # ------------------------------------------------------------------ #
    library_meme_url: Optional[str] = None
    library_top: Optional[str] = None
    library_bottom: Optional[str] = None

    try:
        # Extract topic keywords from post + comment text
        _STOPWORDS = {
            "في", "من", "على", "الى", "عن", "مع", "هذا", "هذه", "ان", "اللي",
            "بس", "كده", "يعني", "بقى", "مش", "مع", "ده", "دي", "دول", "انا",
            "احنا", "هو", "هي", "هم", "كان", "كانت", "بيكون", "لو", "لما",
            "the", "is", "a", "in", "of", "to", "and", "for", "that", "with",
        }
        combined_text = f"{post_text} {comment_text}"
        kws = [w.strip(".,!؟?،") for w in combined_text.split()
               if len(w) > 3 and w.lower() not in _STOPWORDS][:15]

        async with get_session_context() as session:
            candidates = await meme_store.get_memes_for_topic(
                session, country, kws, limit=10
            )

        if candidates:
            import random as _rand
            rng = _rand.Random(persona_seed + hash(post_text[:50]))
            # Weight selection by engagement_score
            weights = [max(m.engagement_score, 0.01) for m in candidates]
            chosen = rng.choices(candidates, weights=weights, k=1)[0]

            library_meme_url = chosen.image_url
            library_top = chosen.top_text_suggestion
            library_bottom = chosen.bottom_text_suggestion
    except Exception as exc:
        logger.debug("Meme library lookup failed: %s", exc)

    # Build caption for library meme
    if library_meme_url:
        # If pre-generated suggestions exist and are non-trivial, skip LLM call
        if library_top and len(library_top) > 3:
            top    = library_top[:45].strip()
            bottom = (library_bottom or "")[:45].strip()
        else:
            cap_prompt = (
                f"Post: {post_text[:200]}\n"
                f"Comment: {comment_text[:150]}\n\n"
                "Write a short punchy Arabic caption (top + bottom text) for a meme image "
                "that responds to this post. Egyptian colloquial (عامية مصرية) only, no MSA.\n"
                "Reply ONLY as JSON: {\"top\": \"...\", \"bottom\": \"...\"}\n"
                "Rules: max 45 chars each, bottom can be empty string."
            )
            try:
                resp = await litellm.acompletion(
                    model=_REACTION_MODEL,
                    messages=[{"role": "user", "content": cap_prompt}],
                    temperature=0.9,
                    max_tokens=100,
                    api_key=_API_KEY,
                )
                raw = (resp.choices[0].message.content or "").strip()
                m = _re.search(r'\{.*?\}', raw, _re.DOTALL)
                if m:
                    data = json.loads(m.group())
                    top    = str(data.get("top",    ""))[:45].strip()
                    bottom = str(data.get("bottom", ""))[:45].strip()
                else:
                    top    = library_top    or ""
                    bottom = library_bottom or ""
            except Exception:
                top    = library_top    or ""
                bottom = library_bottom or ""

        import urllib.parse as _up
        top_enc    = _meme_encode(top) if top else "_"
        bottom_enc = _meme_encode(bottom) if bottom else "_"
        bg_enc     = _up.quote(library_meme_url, safe="")
        meme_url   = f"https://api.memegen.link/images/custom/{top_enc}/{bottom_enc}.png?background={bg_enc}"
        logger.info("Meme [library/%s]: %s", library_meme_url[:60], meme_url[:120])
        return meme_url

    # ------------------------------------------------------------------ #
    # Step 2 — fall back to built-in templates
    # ------------------------------------------------------------------ #
    template_list = "\n".join(
        f"  {i}: [{t[2]}] topics={t[3]}\n     use: {t[4]}"
        for i, t in enumerate(_MEME_TEMPLATES)
    )
    pick_prompt = (
        f"Post: {post_text[:200]}\n"
        f"Comment: {comment_text[:200]}\n\n"
        f"Available Egyptian meme templates:\n{template_list}\n\n"
        "Pick the ONE template whose topic_tags best match the post+comment subject.\n"
        "Then write short punchy Arabic meme text for top and bottom.\n"
        "Reply ONLY as valid JSON (no markdown): {\"index\": N, \"top\": \"...\", \"bottom\": \"...\"}\n"
        "Rules:\n"
        "- top/bottom max 45 chars each\n"
        "- Write in Egyptian colloquial (عامية مصرية), no MSA\n"
        "- Make it genuinely funny and specific to THIS post's topic\n"
        "- Do NOT just pick index 0 or 1 — match the topic\n"
        "- The bottom text can be empty string if the template works with one line"
    )
    try:
        resp = await litellm.acompletion(
            model=_REACTION_MODEL,
            messages=[{"role": "user", "content": pick_prompt}],
            temperature=0.95,
            max_tokens=120,
            api_key=_API_KEY,
        )
        raw = (resp.choices[0].message.content or "").strip()
        m = _re.search(r'\{.*?\}', raw, _re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group())
        idx = int(data.get("index", 0)) % len(_MEME_TEMPLATES)
        top    = str(data.get("top",    ""))[:45].strip()
        bottom = str(data.get("bottom", ""))[:45].strip()
        if not top:
            return None
    except Exception as exc:
        logger.debug("Meme LLM pick failed: %s", exc)
        return None

    meme_type, id_or_bg, name = _MEME_TEMPLATES[idx][:3]

    top_enc    = _meme_encode(top)
    bottom_enc = _meme_encode(bottom) if bottom else "_"

    if meme_type == "custom":
        import urllib.parse as _up
        bg_enc = _up.quote(id_or_bg, safe="")
        meme_url = f"https://api.memegen.link/images/custom/{top_enc}/{bottom_enc}.png?background={bg_enc}"
    else:
        meme_url = f"https://api.memegen.link/images/{id_or_bg}/{top_enc}/{bottom_enc}.png"

    logger.info("Meme [template/%s]: %s", name, meme_url[:120])
    return meme_url


async def _generate_reactions_bg(post_id: UUID, req: GenerateReactionsRequest):
    """
    Background task: sample personas from the DB, apply engagement gate,
    generate LLM comments for the commenter subset, persist FeedReactions.
    """
    from personae.db.session import get_session_context
    from packages.persona_core.sampler import apply_engagement_gate

    post_text: str = ""
    post_image_description: Optional[str] = None

    async with get_session_context() as session:
        post = await session.get(FeedPost, post_id)
        if not post:
            return
        # Extract plain strings while session is open to avoid DetachedInstanceError
        post_text = post.text or ""
        post_image_description = post.image_description
        post.reactions_status = "running"
        session.add(post)
        await session.commit()

    try:
        async with get_session_context() as session:
            # Load up to _MAX_REACTORS personas from DB, random sample
            all_rows = (await session.execute(select(SocialPersona))).scalars().all()
            # Extract facebook_profile dicts while session is open to avoid
            # DetachedInstanceError on JSON columns after session close
            _fp_by_seed: dict[int, Optional[dict]] = {
                r.seed: (dict(r.facebook_profile) if r.facebook_profile else None)
                for r in all_rows
            }

        if not all_rows:
            logger.warning("No SocialPersonas in DB — skipping reaction generation for post %s", post_id)
            async with get_session_context() as session:
                post = await session.get(FeedPost, post_id)
                post.reactions_status = "complete"
                session.add(post)
                await session.commit()
            return

        rng = random.Random(req.seed ^ int(post_id) & 0xFFFFFF)
        sample_rows = rng.sample(all_rows, min(req.n_personas, len(all_rows)))

        # Determine dominant country in the sample for register loading
        countries = [r.country for r in sample_rows if r.country]
        dominant_country = max(set(countries), key=countries.count) if countries else "eg"
        reg = load_register(dominant_country)

        # Convert to PersonaProfile dicts via engagement gate
        profiles = [_row_to_persona_profile(r) for r in sample_rows]
        gated    = apply_engagement_gate(profiles, seed=req.seed,
                                          react_rate=_REACT_RATE, comment_rate=_COMMENT_RATE)

        reactors  = [g for g in gated if g["will_react"]]
        commenters = [g for g in gated if g["will_comment"]]

        # Pre-load deep persona IDs for this sample (avoids per-call DB lookups)
        _deep_id_by_seed: dict[int, Optional[str]] = {
            r.seed: getattr(r, "deep_persona_id", None) for r in sample_rows
        }

        # Deterministic emoji for reactors — blended with personality bias for deep personas
        det_rng = random.Random(req.seed ^ 0xCAFE)
        emoji_keys    = list(reg.emoji_weights.keys())
        base_weights  = list(reg.emoji_weights.values())
        emoji_map: dict[int, str] = {}
        for g in reactors:
            deep_id = _deep_id_by_seed.get(g["seed"])
            if deep_id:
                dp = _get_deep_persona(deep_id, fallback_name=next(
                    (r.deep_persona_name or "" for r in sample_rows if r.seed == g["seed"]), ""
                ))
                if dp:
                    bias = _persona_emoji_bias(dp)
                    weights = [reg.emoji_weights.get(k, 0) * bias.get(k, 1.0) for k in emoji_keys]
                    emoji_map[g["id"]] = det_rng.choices(emoji_keys, weights=weights)[0]
                    continue
            emoji_map[g["id"]] = det_rng.choices(emoji_keys, weights=base_weights)[0]
        for g in gated:
            if not g["will_react"]:
                emoji_map[g["id"]] = "none"

        # LLM comments for a capped sample of commenters
        comment_sample = commenters[:_MAX_LLM_COMMENTS]

        # Build daily world context (weather, prices, hot topics) — cached per day
        _digest_composer = await _get_digest_composer()

        def _world_context_for(seed: int) -> str:
            """Get per-persona world context string."""
            if not _digest_composer:
                return ""
            try:
                row = next((r for r in sample_rows if r.seed == seed), None)
                if not row:
                    return ""
                gov = getattr(row, "governorate", "") or "cairo"
                club = getattr(row, "football_club", "") or ""
                religion = (getattr(row, "religion", "") or "").lower()
                return _digest_composer.for_persona(
                    governorate=gov,
                    interests=[],
                    demographics=[],
                    football_club=club,
                    is_muslim="muslim" in religion or "islam" in religion,
                ).to_prompt_context()
            except Exception:
                return ""

        # Pre-fetch web search for the post topic ONCE (shared across all commenters)
        # This prevents 50 duplicate web searches and ensures all personas are informed
        _shared_web_context = ""
        try:
            from packages.deep_persona.persona.voice_deep import _corpus_query_async

            _search_text = post_text[:200]
            # If post is in English, search in Arabic too for better Egyptian results
            _has_arabic = any(c > '\u0600' for c in _search_text)
            if not _has_arabic:
                # Try transliterating names: "passant soliman" → "بسنت سليمان"
                # Also search the English text as-is with "مصر" appended
                _search_text = _search_text + " مصر Egypt"

            _shared_web_context = await _corpus_query_async(_search_text)

            # If English post returned weak results, try web search directly
            if len(_shared_web_context) < 100 and not _has_arabic:
                try:
                    from packages.world_corpus.retrieval.web_search import search_for_persona
                    _web = await search_for_persona(post_text[:200])
                    if _web:
                        _shared_web_context = _web
                except Exception:
                    pass

            if _shared_web_context:
                logger.info("Shared web context for post: %d chars", len(_shared_web_context))
        except Exception:
            pass

        async def _gen_comment(g: dict, angle_index: int) -> Optional[str]:
            # ── Path A: deep persona — chat-style grounding (matches DM quality) ──
            deep_id = _deep_id_by_seed.get(g["seed"])
            if deep_id:
                rag = _get_rag()
                deep_persona = _get_deep_persona(deep_id, fallback_name=next((r.deep_persona_name or "" for r in sample_rows if r.seed == g["seed"]), ""))
                if rag and deep_persona:
                    try:
                        from packages.deep_persona.persona.voice_deep import build_deep_chat_prompt, _corpus_query_async
                        # Use chat-style system prompt (identity+biography+beliefs upfront)
                        # then deliver post as a conversation message — same path as DM
                        topic = post_text[:200]
                        # Use shared web context (pre-fetched once for all commenters)
                        _cc = _shared_web_context
                        # Merge static world context + personal timeline
                        _wc = _world_context_for(g["seed"])
                        _tc = _get_timeline_context(deep_id, deep_persona.name or "", topic)
                        _combined_ctx = f"{_wc}\n\n{_tc}".strip() if _tc else _wc

                        sys_p = build_deep_chat_prompt(deep_persona, rag, conversation_topic=topic,
                                                         world_context=_combined_ctx,
                                                         corpus_context=_cc)

                        # User turn: show the post and ask for reaction as a Facebook comment
                        stimulus = post_text
                        if post_image_description:
                            stimulus = f"{post_text}\n[الصورة: {post_image_description}]"
                        # Diversify angles — each persona gets a different prompt hint
                        # so they don't all say the same thing
                        _angle_hints = [
                            "علق من تجربتك الشخصية — حاجة حصلتلك أنت.",
                            "علق برأيك — موافق ولا معارض ولية.",
                            "علق بنكتة أو سخرية — زي ما بتعمل مع صحابك.",
                            "علق بسؤال — إيه اللي مش واضحلك في الموضوع ده.",
                            "علق بمعلومة — حاجة تانية الناس مش واخدة بالها منها.",
                            "علق بدعاء أو حكمة — لو ده أسلوبك.",
                            "علق من زاوية مختلفة عن الباقي — قول حاجة محدش قالها.",
                        ]
                        _angle = _angle_hints[angle_index % len(_angle_hints)]

                        usr_p = (
                            f"شفت البوست ده:\n\"{stimulus}\"\n\n"
                            f"اكتب تعليقك على البوست ده زي ما بتعلق على فيسبوك — "
                            f"{_angle} "
                            "بدون لابيلات أو شرح. عامية مصرية فقط."
                        )
                        resp = await litellm.acompletion(
                            model=req.model,
                            messages=[
                                {"role": "system", "content": sys_p},
                                {"role": "user",   "content": usr_p},
                            ],
                            temperature=0.9,
                            max_tokens=120,
                            api_key=_API_KEY,
                        )
                        text = (resp.choices[0].message.content or "").strip()
                        if text and not await _is_egyptian(text):
                            usr_p_retry = usr_p + "\n\nمهم: اكتب بالعامية المصرية فقط، مش فصحى."
                            resp2 = await litellm.acompletion(
                                model=req.model,
                                messages=[
                                    {"role": "system", "content": sys_p},
                                    {"role": "user",   "content": usr_p_retry},
                                ],
                                temperature=0.9,
                                max_tokens=120,
                                api_key=_API_KEY,
                            )
                            retry_text = (resp2.choices[0].message.content or "").strip()
                            if retry_text and await _is_egyptian(retry_text):
                                text = retry_text
                            elif not await _is_egyptian(text):
                                logger.debug("Dialect gate: both attempts MSA, discarding")
                                return None
                        logger.info("Deep comment [%s]: %s…", deep_persona.name or deep_id[:8], text[:60])
                        return text or None
                    except Exception as exc:
                        logger.warning("Deep comment failed for %s, falling back: %s", deep_id[:8], exc)
                        # fall through to classic path

            # ── Path B: classic voice (no deep file) ──────────────────────
            p = PersonaProfile(
                id=g["id"], seed=g["seed"],
                age=g["age"], gender=g["gender"],
                residence=g["residence"], education=g["education"],
                wealth_tier=g["wealth_tier"], country=g.get("country", "eg"),
            )
            fp_dict = _fp_by_seed.get(g["seed"])
            fp: Optional[FacebookProfile] = None
            if fp_dict:
                try:
                    _defaults = {
                        "full_name_ar": "", "full_name_en": "", "username": "",
                        "join_year": "", "bio": "", "avatar_color": "#999",
                        "cover_gradient": [], "about": {}, "life_events": [],
                        "recent_posts": [], "liked_pages": [], "groups": [],
                        "friends_sample": [],
                    }
                    fp = FacebookProfile(**{**_defaults, **fp_dict})
                except Exception as fp_exc:
                    logger.warning("FacebookProfile deserialization failed for seed=%s: %s", g["seed"], fp_exc)
            logger.info("_gen_comment seed=%s fp=%s angle=%s", g["seed"], fp.full_name_ar if fp else "none", angle_index)

            persona_reg = reg if g.get("country", dominant_country) == dominant_country \
                          else load_register(g.get("country", "default"))

            import random as _rnd_h
            _h_rng = _rnd_h.Random(g["seed"] ^ 0xC0FFEE)
            high_humor = _h_rng.random() < persona_reg.high_humor_persona_rate

            from packages.persona_core.voice import build_system_prompt
            system_prompt = build_system_prompt(p, fp, platform="facebook_comments",
                                                cultural_register=persona_reg,
                                                high_humor=high_humor)
            user_prompt = build_comment_prompt(
                p, post_text,
                image_description=post_image_description,
                cultural_register=persona_reg,
                angle_index=angle_index,
                facebook_profile=fp,
                high_humor=high_humor,
            )

            try:
                resp = await litellm.acompletion(
                    model=req.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    temperature=0.9,
                    max_tokens=80,
                    api_key=_API_KEY,
                )
                text = (resp.choices[0].message.content or "").strip()
                if text and not await _is_egyptian(text):
                    user_prompt_retry = user_prompt + "\n\nمهم: اكتب بالعامية المصرية فقط، مش فصحى."
                    resp2 = await litellm.acompletion(
                        model=req.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": user_prompt_retry},
                        ],
                        temperature=0.9,
                        max_tokens=80,
                        api_key=_API_KEY,
                    )
                    retry_text = (resp2.choices[0].message.content or "").strip()
                    if retry_text and await _is_egyptian(retry_text):
                        text = retry_text
                    elif not await _is_egyptian(text):
                        logger.debug("Dialect gate: both attempts MSA, discarding")
                        return None
                return text or None
            except Exception as exc:
                logger.warning("Comment generation failed: %s", exc)
                return None

        sem = asyncio.Semaphore(5)

        # Determine which commenters will attach a meme (seeded, ~12%)
        meme_rng = random.Random(req.seed ^ 0xDEAF)
        meme_seeds: set[int] = {
            g["seed"] for g in comment_sample
            if meme_rng.random() < _MEME_RATE
        }

        # Assign each commenter a unique angle derived from post_id + position
        # so the same persona always comments the same way on the same post,
        # but every commenter in the thread takes a different rhetorical angle.
        _post_id_int = int(post_id) & 0xFFFF
        _n_angles = 10  # len(_COMMENT_ANGLES)

        async def _gen_with_sem(g: dict, angle_idx: int) -> tuple[dict, Optional[str], Optional[str]]:
            async with sem:
                text = await _gen_comment(g, angle_idx)
                meme_url: Optional[str] = None
                if text and g["seed"] in meme_seeds:
                    meme_url = await _generate_meme(post_text, text, g["seed"])
            return g, text, meme_url

        comment_results = await asyncio.gather(*[
            _gen_with_sem(g, (_post_id_int + i) % _n_angles)
            for i, g in enumerate(comment_sample)
        ])
        comment_map: dict[int, Optional[str]] = {g["id"]: text for g, text, _ in comment_results}
        meme_map: dict[int, Optional[str]]    = {g["id"]: murl for g, _, murl in comment_results}

        # Persist FeedReactions — map gated dict index back to SocialPersona row
        row_by_seed = {r.seed: r for r in sample_rows}

        # reaction_id_by_persona_id: used to attach replies to parent rows
        reaction_id_by_gated_id: dict[int, UUID] = {}

        async with get_session_context() as session:
            # Load existing persona_ids that already reacted to this post
            existing_stmt = select(FeedReaction.persona_id).where(FeedReaction.post_id == post_id)
            existing_persona_ids: set = set((await session.execute(existing_stmt)).scalars().all())

            for g in gated:
                sp_row = row_by_seed.get(g["seed"])
                if not sp_row:
                    continue
                # Skip personas that already have a reaction on this post
                if sp_row.id in existing_persona_ids:
                    continue
                reaction = FeedReaction(
                    post_id           = post_id,
                    persona_id        = sp_row.id,
                    emoji             = emoji_map.get(g["id"], "none"),
                    comment_text      = comment_map.get(g["id"]) if g["will_comment"] else None,
                    meme_url          = meme_map.get(g["id"]) if g["will_comment"] else None,
                    private_sentiment = "neutral",
                )
                session.add(reaction)
                await session.flush()   # populate reaction.id
                reaction_id_by_gated_id[g["id"]] = reaction.id
                existing_persona_ids.add(sp_row.id)  # prevent duplicates within this batch

            await session.commit()

        # ── Reply-thread generation ────────────────────────────────────────
        # Build list of (commenter_gated, reaction_id, comment_text) for comments that landed
        top_comments = [
            (g, reaction_id_by_gated_id[g["id"]], comment_map[g["id"]])
            for g in comment_sample
            if g["will_comment"] and comment_map.get(g["id"])
            and g["id"] in reaction_id_by_gated_id
        ]

        # Personas not in comment_sample can be repliers (use remaining gated reactors)
        commenter_ids = {g["id"] for g in comment_sample}
        potential_repliers = [g for g in gated if g["will_react"] and g["id"] not in commenter_ids]

        reply_rng = random.Random(req.seed ^ 0xBEEF)

        # Select which comments get replies
        n_to_reply = min(int(len(top_comments) * _REPLY_RATE) + 1, _MAX_LLM_REPLIES, len(top_comments))
        comments_to_reply = reply_rng.sample(top_comments, min(n_to_reply, len(top_comments)))

        async def _gen_reply(replier_g: dict, commenter_g: dict, comment_text: str) -> Optional[str]:
            # ── Path A: deep persona — chat-style reply ────────────────────
            deep_id = _deep_id_by_seed.get(replier_g["seed"])
            if deep_id:
                rag = _get_rag()
                deep_persona = _get_deep_persona(deep_id, fallback_name=next((r.deep_persona_name or "" for r in sample_rows if r.seed == replier_g["seed"]), ""))
                if rag and deep_persona:
                    try:
                        from packages.deep_persona.persona.voice_deep import build_deep_chat_prompt, _corpus_query_async
                        _cc_reply = ""
                        try:
                            _cc_reply = await _corpus_query_async(post_text[:200])
                        except Exception:
                            pass
                        _wc_r = _world_context_for(replier_g["seed"])
                        _tc_r = _get_timeline_context(deep_id, deep_persona.name or "", post_text[:200])
                        _ctx_r = f"{_wc_r}\n\n{_tc_r}".strip() if _tc_r else _wc_r
                        sys_p = build_deep_chat_prompt(deep_persona, rag, conversation_topic=post_text[:200],
                                                         world_context=_ctx_r,
                                                         corpus_context=_cc_reply)
                        usr_p = (
                            f"البوست ده اتنشر:\n\"{post_text[:300]}\"\n\n"
                            f"وحد علّق:\n\"{comment_text}\"\n\n"
                            "رد على التعليق ده من وجهة نظرك أنت — زي ما بترد على فيسبوك. "
                            "عامية مصرية فقط، بدون لابيلات."
                        )
                        resp = await litellm.acompletion(
                            model=req.model,
                            messages=[
                                {"role": "system", "content": sys_p},
                                {"role": "user",   "content": usr_p},
                            ],
                            temperature=0.9,
                            max_tokens=80,
                            api_key=_API_KEY,
                        )
                        text = (resp.choices[0].message.content or "").strip()
                        logger.info("Deep reply [%s]: %s…", deep_persona.name or deep_id[:8], text[:60])
                        return text or None
                    except Exception as exc:
                        logger.warning("Deep reply failed for %s, falling back: %s", deep_id[:8], exc)

            # ── Path B: classic voice (no deep file) ──────────────────────
            replier = PersonaProfile(
                id=replier_g["id"], seed=replier_g["seed"],
                age=replier_g["age"], gender=replier_g["gender"],
                residence=replier_g["residence"], education=replier_g["education"],
                wealth_tier=replier_g["wealth_tier"], country=replier_g.get("country", "eg"),
            )
            author = PersonaProfile(
                id=commenter_g["id"], seed=commenter_g["seed"],
                age=commenter_g["age"], gender=commenter_g["gender"],
                residence=commenter_g["residence"], education=commenter_g["education"],
                wealth_tier=commenter_g["wealth_tier"], country=commenter_g.get("country", "eg"),
            )
            fp_replier_dict = _fp_by_seed.get(replier_g["seed"])
            fp_replier: Optional[FacebookProfile] = None
            if fp_replier_dict:
                try:
                    fp_replier = FacebookProfile(**fp_replier_dict)
                except Exception:
                    fp_replier = None

            dist   = social_distance(vars(replier), vars(author))
            stance = reply_stance(dist, reply_rng)
            replier_reg = load_register(replier_g.get("country", dominant_country))

            from packages.persona_core.voice import build_system_prompt
            system_prompt = build_system_prompt(replier, fp_replier, platform="facebook_comments",
                                                cultural_register=replier_reg)
            reply_prompt  = build_reply_prompt(
                replier           = replier,
                original_comment  = comment_text,
                original_author   = author,
                stance            = stance,
                post_context      = post_text[:200],
                cultural_register = replier_reg,
            )
            try:
                resp = await litellm.acompletion(
                    model=req.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": reply_prompt},
                    ],
                    temperature=0.9,
                    max_tokens=80,
                    api_key=_API_KEY,
                )
                return (resp.choices[0].message.content or "").strip() or None
            except Exception as exc:
                logger.warning("Reply generation failed: %s", exc)
                return None

        async def _reply_with_sem(replier_g, commenter_g, comment_text):
            async with sem:
                text = await _gen_reply(replier_g, commenter_g, comment_text)
            return replier_g, text

        reply_tasks = []
        replier_to_parent: dict = {}   # replier gated id → parent reaction id
        reply_count = 0
        for commenter_g, parent_rxn_id, comment_text in comments_to_reply:
            if reply_count >= _MAX_LLM_REPLIES or not potential_repliers:
                break
            replier_g = reply_rng.choice(potential_repliers)
            replier_to_parent[replier_g["id"]] = (parent_rxn_id, commenter_g)
            reply_tasks.append(_reply_with_sem(replier_g, commenter_g, comment_text))
            reply_count += 1

        if reply_tasks:
            reply_results = await asyncio.gather(*reply_tasks)

            async with get_session_context() as session:
                for replier_g, reply_text in reply_results:
                    if not reply_text:
                        continue
                    parent_rxn_id, commenter_g = replier_to_parent[replier_g["id"]]
                    sp_row = row_by_seed.get(replier_g["seed"])
                    if not sp_row:
                        continue
                    reply_reaction = FeedReaction(
                        post_id            = post_id,
                        persona_id         = sp_row.id,
                        parent_reaction_id = parent_rxn_id,
                        emoji              = "none",
                        comment_text       = reply_text,
                        private_sentiment  = "neutral",
                    )
                    session.add(reply_reaction)
                await session.commit()

        async with get_session_context() as session:
            post = await session.get(FeedPost, post_id)
            post.reactions_status = "complete"
            session.add(post)
            await session.commit()

    except Exception as exc:
        logger.exception("Reaction generation failed for post %s: %s", post_id, exc)
        async with get_session_context() as session:
            post = await session.get(FeedPost, post_id)
            if post:
                post.reactions_status = "pending"
                session.add(post)
                await session.commit()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/posts", response_model=FeedPostRead, status_code=201)
async def create_post(
    req: CreatePostRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """Create a new post in the feed."""
    if req.author_persona_id:
        author = await session.get(SocialPersona, req.author_persona_id)
        if not author:
            raise HTTPException(status_code=404, detail="Author persona not found")

    # Auto-analyze image if URL provided and no manual description given
    image_description = req.image_description
    if req.image_url and not image_description and _API_KEY:
        image_description = await _analyze_image(req.image_url)

    post = FeedPost(
        author_persona_id = req.author_persona_id,
        author_label      = req.author_label or ("You" if not req.author_persona_id else None),
        text              = req.text,
        platform          = req.platform,
        topic_tag         = req.topic_tag,
        image_url         = req.image_url,
        image_description = image_description,
        reactions_status  = "pending",
    )
    session.add(post)
    await session.commit()
    await session.refresh(post)

    if req.trigger_reactions and _API_KEY:
        background_tasks.add_task(
            _generate_reactions_bg, post.id, GenerateReactionsRequest()
        )

    return await _build_post_read(post, session)


# ── Poll endpoints ────────────────────────────────────────────────────────────

@router.post("/polls", response_model=FeedPostRead, status_code=201)
async def create_poll(
    req: CreatePollRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Create a poll in the feed. Optionally auto-fetches market context and
    triggers autonomous persona voting.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    # Fetch market context if requested
    market_context = ""
    if req.fetch_market_context:
        try:
            from packages.cmc.survey_context import SurveyMarketContext
            ctx = SurveyMarketContext(country="EG")
            market_context = await ctx.build(
                survey_title=req.question,
                questions=list(req.options.values()),
            )
            logger.info("Poll market context: %d chars", len(market_context))
        except Exception as exc:
            logger.warning("Market context fetch failed (non-fatal): %s", exc)

    post = FeedPost(
        author_label      = "📊 Poll",
        text              = req.question,
        platform          = "facebook",
        topic_tag         = req.topic_tag,
        poll_options       = req.options,
        poll_market_context= market_context or None,
        reactions_status  = "pending" if req.trigger_voting else "complete",
    )
    session.add(post)
    await session.commit()
    await session.refresh(post)

    if req.trigger_voting:
        background_tasks.add_task(
            _poll_voting_bg, post.id, req.options, market_context,
            req.n_voters, req.seed, req.model,
        )

    return await _build_post_read(post, session)


@router.get("/posts/{post_id}/poll-results", response_model=PollResultsResponse)
async def get_poll_results(
    post_id: UUID,
    session: AsyncSession = Depends(get_session),
):
    """Get detailed poll results with demographic breakdowns."""
    post = await session.get(FeedPost, post_id)
    if not post:
        raise HTTPException(status_code=404)
    if not post.poll_options:
        raise HTTPException(status_code=400, detail="This post is not a poll")

    stmt = select(FeedReaction).where(FeedReaction.post_id == post_id)
    reactions = (await session.execute(stmt)).scalars().all()
    poll_votes = [r for r in reactions if r.emoji and r.emoji.startswith("poll_")]

    # Aggregate results
    vote_counts: dict[str, int] = Counter()
    by_gender: dict[str, dict[str, int]] = {}
    by_age: dict[str, dict[str, int]] = {}
    by_wealth: dict[str, dict[str, int]] = {}
    voter_comments: list[CommentPreview] = []

    for v in poll_votes:
        letter = v.emoji.replace("poll_", "")
        vote_counts[letter] += 1

        persona_row = await session.get(SocialPersona, v.persona_id)
        if persona_row:
            by_gender.setdefault(letter, Counter())[persona_row.gender] += 1
            by_age.setdefault(letter, Counter())[persona_row.age] += 1
            by_wealth.setdefault(letter, Counter())[persona_row.wealth_tier] += 1

            if v.comment_text:
                voter_comments.append(CommentPreview(
                    reaction_id=v.id, persona_id=v.persona_id,
                    display_name=_display_name(persona_row),
                    age=persona_row.age, gender=persona_row.gender,
                    residence=persona_row.residence, wealth_tier=persona_row.wealth_tier,
                    text=v.comment_text,
                ))

    total = sum(vote_counts.values())
    return PollResultsResponse(
        post_id=post_id,
        question=post.text,
        options=post.poll_options,
        total_votes=total,
        results=dict(vote_counts),
        results_pct={k: round(100 * n / total, 1) if total else 0 for k, n in vote_counts.items()},
        by_gender={k: dict(v) for k, v in by_gender.items()},
        by_age={k: dict(v) for k, v in by_age.items()},
        by_wealth_tier={k: dict(v) for k, v in by_wealth.items()},
        voter_comments=voter_comments[:20],
    )


async def _poll_voting_bg(
    post_id: UUID,
    options: dict[str, str],
    market_context: str,
    n_voters: int,
    seed: int,
    model: str,
):
    """Background: have personas vote on a poll using their deep persona profiles."""
    import json as _json
    from personae.db.session import get_session_context

    async with get_session_context() as session:
        post = await session.get(FeedPost, post_id)
        if not post:
            return

        post.reactions_status = "running"
        await session.commit()

        # Sample personas
        all_rows = (await session.execute(select(SocialPersona))).scalars().all()
        if not all_rows:
            logger.warning("No personas for poll voting")
            post.reactions_status = "complete"
            await session.commit()
            return

        rng = random.Random(seed)
        voters = rng.sample(all_rows, min(n_voters, len(all_rows)))

        # Build options string
        options_str = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
        question = post.text

        # Pre-load RAG once
        rag = _get_rag()

        sem = asyncio.Semaphore(5)

        async def _vote(row: SocialPersona):
            async with sem:
                name = row.deep_persona_name or "?"

                # Reuse the same deep persona voice system used for comments/DMs
                deep_persona = _get_deep_persona(
                    row.deep_persona_id or "", fallback_name=name
                )
                if not deep_persona or not rag:
                    return

                try:
                    from packages.deep_persona.persona.voice_deep import build_deep_chat_prompt
                    _tc_poll = _get_timeline_context(row.deep_persona_id or "", name, question[:200])
                    _poll_ctx = f"{market_context}\n\n{_tc_poll}".strip() if _tc_poll else market_context
                    sys_prompt = build_deep_chat_prompt(
                        deep_persona, rag,
                        conversation_topic=question[:200],
                        world_context=_poll_ctx,
                    )
                except Exception as exc:
                    logger.warning("build_deep_chat_prompt failed for %s: %s", name, exc)
                    return

                user_msg = (
                    f"شفت استطلاع رأي على فيسبوك:\n"
                    f"📊 \"{question}\"\n\n"
                    f"{options_str}\n\n"
                    "اختار حرف واحد بس في أول سطر (A, B, C...) "
                    "وبعدين اكتب تعليق قصير بالعامية المصرية في السطر التاني."
                )

                try:
                    resp = await litellm.acompletion(
                        model=f"anthropic/{model}",
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_msg},
                        ],
                        max_tokens=100,
                        api_key=_API_KEY,
                    )
                    raw = resp.choices[0].message.content.strip()

                    # Parse: first line = letter, rest = comment
                    lines = raw.split("\n", 1)
                    letter = lines[0].strip().rstrip(".)")
                    if letter and letter[0].upper() in options:
                        letter = letter[0].upper()
                    else:
                        for ch in lines[0]:
                            if ch.upper() in options:
                                letter = ch.upper()
                                break
                        else:
                            letter = list(options.keys())[0]

                    comment = lines[1].strip() if len(lines) > 1 else None

                    reaction = FeedReaction(
                        post_id=post_id,
                        persona_id=row.id,
                        emoji=f"poll_{letter}",
                        comment_text=comment,
                        private_sentiment="neutral",
                    )
                    session.add(reaction)
                    await session.flush()
                except Exception as exc:
                    logger.error("Poll vote failed for %s: %s", name, exc)


        await asyncio.gather(*[_vote(row) for row in voters])

        post.reactions_status = "complete"
        await session.commit()
        logger.info("Poll voting complete: %d voters for post %s", len(voters), post_id)


@router.get("", response_model=FeedPage)
async def list_feed(
    offset: int = Query(0, ge=0),
    limit:  int = Query(20, ge=1, le=100),
    topic_tag: Optional[str] = Query(None),
    viewer_id: Optional[str] = Query(None, description="SocialPersona UUID — followed posts ranked first"),
    session: AsyncSession = Depends(get_session),
):
    """
    List feed posts with reaction counts and comment previews.

    Without viewer_id: newest-first.
    With viewer_id: posts by followed personas ranked first (by edge weight),
    then all remaining posts by recency.  Nothing is hidden.
    """
    stmt = select(FeedPost).order_by(FeedPost.created_at.desc())
    if topic_tag:
        stmt = stmt.where(FeedPost.topic_tag == topic_tag)

    all_posts = (await session.execute(stmt)).scalars().all()

    # ── Ranked feed when viewer_id supplied ──────────────────────────────────
    if viewer_id:
        try:
            viewer_uuid = UUID(viewer_id)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid viewer_id UUID")

        edge_stmt = select(SocialEdge).where(SocialEdge.follower_id == viewer_uuid)
        edges = (await session.execute(edge_stmt)).scalars().all()
        follow_weight: dict[UUID, float] = {e.following_id: e.weight for e in edges}

        def _rank_key(post: FeedPost):
            author = post.author_persona_id
            # Primary: edge weight for followed authors (desc); 0 if not followed
            # Secondary: recency (desc) as tiebreaker
            w = follow_weight.get(author, 0.0) if author else 0.0
            return (-w, -post.created_at.timestamp())

        all_posts = sorted(all_posts, key=_rank_key)

    total = len(all_posts)
    page  = all_posts[offset: offset + limit]

    posts = [await _build_post_read(p, session) for p in page]
    return FeedPage(total=total, offset=offset, limit=limit, posts=posts)


@router.get("/posts/{post_id}", response_model=FeedPostRead)
async def get_post(
    post_id: str,
    session: AsyncSession = Depends(get_session),
):
    """Get a single post with full reaction and comment detail."""
    try:
        uid = UUID(post_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Post not found")
    post = await session.get(FeedPost, uid)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    return await _build_post_read(post, session, comment_limit=50)


def _pct(n: int, total: int) -> float:
    return round(100 * n / total, 1) if total else 0.0


@router.get("/posts/{post_id}/reactions/breakdown", response_model=ReactionBreakdown)
async def get_reaction_breakdown(
    post_id: str,
    session: AsyncSession = Depends(get_session),
):
    """
    Full demographic breakdown of reactions on a post.

    Returns emoji distribution + splits by age, gender, residence and
    wealth tier, plus private sentiment counts and all comment texts.
    """
    try:
        uid = UUID(post_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Post not found")
    post = await session.get(FeedPost, uid)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")

    stmt = select(FeedReaction).where(FeedReaction.post_id == uid)
    reactions = (await session.execute(stmt)).scalars().all()

    if not reactions:
        return ReactionBreakdown(
            post_id=uid, total_reactions=0, total_comments=0,
            private_sentiment={}, by_emoji=[], by_age={}, by_gender={},
            by_residence={}, by_wealth_tier={}, top_commenters=[],
        )

    # Load persona rows for all reactors (batch)
    persona_ids = list({r.persona_id for r in reactions})
    persona_map: dict[UUID, SocialPersona] = {}
    for pid in persona_ids:
        row = await session.get(SocialPersona, pid)
        if row:
            persona_map[pid] = row

    reactors = [r for r in reactions if r.emoji != "none"]
    total    = len(reactors)

    # ── Emoji distribution ─────────────────────────────────────────────────
    emoji_counts = Counter(r.emoji for r in reactors)
    by_emoji = [
        EmojiBreakdown(emoji=e, count=c, pct=_pct(c, total))
        for e, c in sorted(emoji_counts.items(), key=lambda x: -x[1])
    ]

    # ── Private sentiment ──────────────────────────────────────────────────
    sentiment_counts = Counter(r.private_sentiment for r in reactions)

    # ── Demographic breakdown helper ───────────────────────────────────────
    DIM_VALUES = {
        "age":        ["18-34", "35-54", "55+"],
        "gender":     ["male", "female"],
        "residence":  ["urban", "rural"],
        "wealth_tier":["low", "lower_middle", "upper_middle", "high"],
    }

    def _breakdown_by(dim: str) -> dict[str, list[DemographicSlice]]:
        """For each emoji, return the demographic split across `dim` values."""
        result: dict[str, list[DemographicSlice]] = {}
        for emoji in emoji_counts:
            emoji_reactors = [r for r in reactors if r.emoji == emoji]
            dim_counts: Counter = Counter()
            for r in emoji_reactors:
                p = persona_map.get(r.persona_id)
                if p:
                    dim_counts[getattr(p, dim)] += 1
            n_emoji = len(emoji_reactors)
            result[emoji] = [
                DemographicSlice(label=v, count=dim_counts[v], pct=_pct(dim_counts[v], n_emoji))
                for v in DIM_VALUES[dim]
            ]
        return result

    # ── Comments ───────────────────────────────────────────────────────────
    comment_rows = [r for r in reactions if r.comment_text]
    top_commenters = []
    for r in comment_rows:
        p = persona_map.get(r.persona_id)
        if p:
            top_commenters.append(CommentPreview(
                persona_id   = r.persona_id,
                display_name = _display_name(p),
                age          = p.age,
                gender       = p.gender,
                residence    = p.residence,
                wealth_tier  = p.wealth_tier,
                text         = r.comment_text,
            ))

    return ReactionBreakdown(
        post_id          = uid,
        total_reactions  = total,
        total_comments   = len(comment_rows),
        private_sentiment= dict(sentiment_counts),
        by_emoji         = by_emoji,
        by_age           = _breakdown_by("age"),
        by_gender        = _breakdown_by("gender"),
        by_residence     = _breakdown_by("residence"),
        by_wealth_tier   = _breakdown_by("wealth_tier"),
        top_commenters   = top_commenters,
    )


@router.post("/posts/{post_id}/reactions/generate", status_code=202)
async def generate_reactions(
    post_id: str,
    req: GenerateReactionsRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Trigger reaction generation for an existing post.

    Samples up to `n_personas` from the persisted SocialPersona pool,
    applies the engagement gate, assigns deterministic emojis to all reactors,
    and calls the LLM for up to 30 commenters.  Runs in the background.

    Returns immediately with 202 Accepted.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")
    try:
        uid = UUID(post_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Post not found")
    post = await session.get(FeedPost, uid)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    if post.reactions_status == "running":
        raise HTTPException(status_code=409, detail="Reaction generation already running for this post")

    background_tasks.add_task(_generate_reactions_bg, uid, req)
    return {"post_id": post_id, "status": "accepted"}


# ── SSE stream ────────────────────────────────────────────────────────────────

async def _feed_event_generator(request: Request, poll_interval: float = 3.0) -> AsyncIterator[str]:
    """
    Server-Sent Events generator.

    Polls the DB every `poll_interval` seconds and emits new posts as they appear.
    Sends a heartbeat comment every cycle to keep the connection alive.
    """
    from personae.db.session import get_session_context

    last_seen_id: Optional[str] = None

    while True:
        if await request.is_disconnected():
            break

        try:
            async with get_session_context() as session:
                stmt = select(FeedPost).order_by(FeedPost.created_at.desc()).limit(1)
                latest = (await session.execute(stmt)).scalars().first()

                if latest and str(latest.id) != last_seen_id:
                    # Fetch the last 5 posts to catch rapid bursts
                    stmt_recent = (
                        select(FeedPost)
                        .order_by(FeedPost.created_at.desc())
                        .limit(5)
                    )
                    recent_posts = (await session.execute(stmt_recent)).scalars().all()

                    for post in reversed(recent_posts):
                        pid = str(post.id)
                        if pid == last_seen_id:
                            break
                        post_data = await _build_post_read(post, session)
                        payload = post_data.model_dump()
                        yield f"event: new_post\ndata: {json.dumps(payload, default=str)}\n\n"

                    last_seen_id = str(latest.id)
                else:
                    # Heartbeat — keeps proxies from closing idle connections
                    yield f": heartbeat {datetime.utcnow().isoformat()}\n\n"

        except Exception as exc:
            logger.warning("SSE poll error: %s", exc)
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

        await asyncio.sleep(poll_interval)


@router.get("/stream")
async def feed_stream(request: Request):
    """
    Server-Sent Events stream of new feed posts.

    Connect with EventSource in the browser:
        const es = new EventSource('/feed/stream');
        es.addEventListener('new_post', e => console.log(JSON.parse(e.data)));

    Emits `new_post` events as new posts appear.
    Sends heartbeat comments every 3 s to keep the connection alive.
    """
    return StreamingResponse(
        _feed_event_generator(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control":  "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering
        },
    )


# ── Autonomous post scheduler ─────────────────────────────────────────────────

class SchedulerRequest(BaseModel):
    n_posts: int = Field(5, ge=1, le=50, description="Number of posts to generate")
    seed: int = Field(42)
    topic_hint: Optional[str] = Field(
        None,
        description="Manual topic override. If None and use_topic_pool=True, "
                    "topics are drawn automatically from the trending topic pool.",
    )
    use_topic_pool: bool = Field(
        True,
        description="When topic_hint is None, draw topics from the topic pool. "
                    "Set False to fall back to persona's own recent_life.",
    )
    model: str = Field("claude-sonnet-4-6")
    trigger_reactions: bool = Field(True, description="Auto-generate reactions for each post")
    reaction_n_personas: int = Field(50, ge=1, le=_MAX_REACTORS)


_POST_GENERATION_PROMPT = """\
You are {name} ({name_en}), a real Egyptian person on Facebook.

{backstory}

Currently on your mind: {recent_life}

{topic_line}

Write a short authentic Facebook post — 1-3 sentences, in your natural voice.
Egyptian colloquial Arabic (عامية مصرية) with natural English code-switching where it fits.
No hashtags. No formal Arabic. Just how you'd actually type on Facebook.
Only the post text, nothing else."""


_POST_MODEL = "claude-sonnet-4-6"  # Sonnet for posts — Haiku refuses named-persona roleplay

async def _generate_persona_post(row: SocialPersona, topic_hint: Optional[str], model: str, meme_context: Optional[str] = None) -> Optional[str]:
    # ── Deep persona path (RAG-grounded, avoids safety refusals) ──────────────
    if row.deep_persona_id:
        deep = _get_deep_persona(row.deep_persona_id, fallback_name=row.deep_persona_name or "")
        rag  = _get_rag()
        if deep and rag:
            try:
                from packages.deep_persona.persona.voice_deep import build_deep_chat_prompt
                topic = topic_hint or meme_context or ""
                # Build world context for this persona's post generation
                _post_world_ctx = ""
                try:
                    _pc = await _get_digest_composer()
                    if _pc:
                        gov = getattr(row, "governorate", "") or "cairo"
                        club = getattr(row, "football_club", "") or ""
                        rel = (getattr(row, "religion", "") or "").lower()
                        _post_world_ctx = _pc.for_persona(
                            governorate=gov, interests=[], demographics=[],
                            football_club=club, is_muslim="muslim" in rel,
                        ).to_prompt_context()
                except Exception:
                    pass
                _cc_post = ""
                try:
                    from packages.deep_persona.persona.voice_deep import _corpus_query_async
                    _cc_post = await _corpus_query_async(topic) if topic else ""
                except Exception:
                    pass
                _tc_post = _get_timeline_context(row.deep_persona_id or "", deep.name or "", topic or "")
                _ctx_post = f"{_post_world_ctx}\n\n{_tc_post}".strip() if _tc_post else _post_world_ctx
                system_prompt = build_deep_chat_prompt(deep, rag, conversation_topic=topic,
                                                       world_context=_ctx_post,
                                                       corpus_context=_cc_post)
                if meme_context:
                    user_msg = (
                        f"اكتب بوست قصير على Facebook بمناسبة الميم ده اللي بتشاركه: {meme_context}\n"
                        "جملة أو اتنين بالعامية المصرية. بس النص، من غير هاشتاقات."
                    )
                elif topic_hint:
                    user_msg = (
                        f"الموضوع ده بيترند دلوقتي على السوشيال ميديا في مصر:\n"
                        f"\"{topic_hint}\"\n\n"
                        f"اكتب رأيك أو تعليقك عن الموضوع ده بالظبط كبوست على Facebook. "
                        f"لازم البوست يكون عن الموضوع ده مش أي حاجة تانية. "
                        f"جملة أو اتنين بالعامية المصرية. بس النص، من غير هاشتاقات."
                    )
                else:
                    user_msg = (
                        "اكتب بوست قصير على Facebook عن أي حاجة في بالك النهارده.\n"
                        "جملة أو اتنين بالعامية المصرية. بس النص، من غير هاشتاقات."
                    )
                resp = await litellm.acompletion(
                    model=_POST_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_msg},
                    ],
                    temperature=0.9,
                    max_tokens=250,
                    api_key=_API_KEY,
                )
                text = (resp.choices[0].message.content or "").strip()
                if text and not await _is_egyptian(text):
                    resp2 = await litellm.acompletion(
                        model=_POST_MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": user_msg + "\n\nمهم: اكتب بالعامية المصرية فقط، مش فصحى."},
                        ],
                        temperature=0.9,
                        max_tokens=250,
                        api_key=_API_KEY,
                    )
                    retry_text = (resp2.choices[0].message.content or "").strip()
                    if retry_text and await _is_egyptian(retry_text):
                        text = retry_text
                    elif not await _is_egyptian(text):
                        logger.debug("Dialect gate: both attempts MSA, discarding post")
                        return None
                return text or None
            except Exception as exc:
                logger.warning("Deep post generation failed for %s: %s", row.deep_persona_id, exc)
                # fall through to classic path

    # ── Classic path ──────────────────────────────────────────────────────────
    fp = row.facebook_profile or {}
    name    = fp.get("full_name_ar") or f"{row.age} {row.gender}"
    name_en = fp.get("full_name_en") or ""
    backstory   = fp.get("backstory")   or f"A {row.age} {row.gender} from {row.residence} Egypt."
    recent_life = fp.get("recent_life") or "daily life"
    if meme_context:
        topic_line = f"You are sharing a meme about: {meme_context}. Write a short caption or reaction to go with it."
    else:
        topic_line  = f"Write about: {topic_hint}" if topic_hint else "Write about something on your mind today."

    prompt = _POST_GENERATION_PROMPT.format(
        name=name, name_en=name_en,
        backstory=backstory, recent_life=recent_life,
        topic_line=topic_line,
    )
    try:
        resp = await litellm.acompletion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=120,
            api_key=_API_KEY,
        )
        return (resp.choices[0].message.content or "").strip() or None
    except Exception as exc:
        logger.warning("Post generation failed for persona %s: %s", row.id, exc)
        return None


@router.post("/scheduler/run", status_code=202)
async def run_scheduler(
    req: SchedulerRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Have N randomly-selected personas autonomously generate and post content.

    Each persona draws from their backstory / recent_life to write an
    authentic post in their own voice.  Optionally auto-triggers reaction
    generation on each new post.

    Runs in the background; returns 202 immediately.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    all_personas = (await session.execute(select(SocialPersona))).scalars().all()
    if not all_personas:
        raise HTTPException(status_code=409, detail="No SocialPersonas in DB. Run /social-personas/generate first.")

    rng = random.Random(req.seed)
    chosen = rng.sample(all_personas, min(req.n_posts, len(all_personas)))

    background_tasks.add_task(_scheduler_bg, chosen, req)
    return {"status": "accepted", "n_personas_selected": len(chosen)}


async def _scheduler_bg(personas: list[SocialPersona], req: SchedulerRequest):
    """Background: generate posts for each chosen persona, then trigger reactions."""
    sem = asyncio.Semaphore(3)

    # Resolve topics — primary sources: trends24 + elfann (real Egyptian trending)
    topic_pool_topics: list[Optional[str]] = []
    if req.topic_hint:
        topic_pool_topics = [req.topic_hint] * len(personas)
    elif req.use_topic_pool:
        rng = random.Random(req.seed)
        live_topics: list[str] = []

        # Primary: trends24 Egypt trending
        try:
            from packages.world_feed.sources.trends24 import fetch_egypt_trends
            trends = await fetch_egypt_trends()
            for t in trends:
                display = t["topic"].lstrip("#").replace("_", " ")
                if len(display) > 3:
                    live_topics.append(display)
        except Exception as exc:
            logger.debug("trends24 failed: %s", exc)

        # Primary: elfann entertainment news
        try:
            from packages.world_feed.sources.elfann import fetch_elfann_news
            elfann = await fetch_elfann_news(max_results=10)
            for e in elfann:
                live_topics.append(e["title"])
        except Exception as exc:
            logger.debug("elfann failed: %s", exc)

        if live_topics:
            # Shuffle and assign different topics to each persona
            rng.shuffle(live_topics)
            topic_pool_topics = [live_topics[i % len(live_topics)] for i in range(len(personas))]
            logger.info("Scheduler topics from trends24+elfann: %d available", len(live_topics))
        else:
            # Fallback to existing topic pool
            country = personas[0].country if personas else "eg"
            pool = get_pool(country)
            if pool.is_empty:
                try:
                    await pool.refresh()
                except Exception:
                    pass
            sampled = pool.sample(n=len(personas), rng=rng)
            topic_pool_topics = [t.title for t in sampled] if sampled else [None] * len(personas)
            while len(topic_pool_topics) < len(personas):
                topic_pool_topics.append(None)
    else:
        topic_pool_topics = [None] * len(personas)

    async def _one(row: SocialPersona, topic: Optional[str]):
        # Find a relevant image for ~50% of posts
        image_url: Optional[str] = None
        meme_context = None
        if topic and rng.random() < _POST_IMAGE_RATE:
            image_url = await _find_topic_image(topic)
            if not image_url:
                # Fallback: try meme library
                try:
                    from personae.meme_library import store as meme_store
                    from personae.db.session import get_session_context as _gsc
                    async with _gsc() as _ms:
                        top_memes = await meme_store.get_top_memes(_ms, country="eg", limit=20)
                    if top_memes:
                        chosen_meme = rng.choice(top_memes)
                        image_url = chosen_meme.image_url
                        meme_context = chosen_meme.description or ""
                except Exception:
                    pass

        async with sem:
            text = await _generate_persona_post(row, topic, req.model, meme_context=meme_context)
        if not text:
            return

        from personae.db.session import get_session_context
        async with get_session_context() as session:
            post = FeedPost(
                author_persona_id = row.id,
                text              = text,
                platform          = "facebook",
                topic_tag         = topic,
                image_url         = image_url,
                reactions_status  = "pending",
            )
            session.add(post)
            await session.commit()
            await session.refresh(post)
            post_id = post.id

        if req.trigger_reactions and _API_KEY:
            await _generate_reactions_bg(
                post_id,
                GenerateReactionsRequest(n_personas=req.reaction_n_personas, seed=req.seed, model=_REACTION_MODEL),
            )

    await asyncio.gather(*[_one(row, topic) for row, topic in zip(personas, topic_pool_topics)])


# ── Topic pool endpoints ───────────────────────────────────────────────────────

class InjectTopicRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    summary: str = Field("", max_length=1000)
    tags: list[str] = Field(default_factory=list)
    country: str = Field("eg")


@router.get("/topics")
async def list_topics(
    country: str = "eg",
    limit: int = 50,
):
    """List current topics in the pool for a country."""
    pool = get_pool(country)
    topics = pool.list_topics(limit=limit)
    return {
        "country": country,
        "total":   pool.size,
        "topics":  [t.to_dict() for t in topics],
    }


@router.post("/topics/refresh", status_code=202)
async def refresh_topics(
    country: str = "eg",
    background_tasks: BackgroundTasks = None,
    force: bool = False,
):
    """
    Trigger a background refresh of the topic pool from RSS and GDELT.

    Returns 202 immediately; fetch runs in background.
    """
    async def _do_refresh():
        pool = get_pool(country)
        n = await pool.refresh(force=force)
        logger.info("Topic pool refreshed for %s: %d new topics", country, n)

    if background_tasks:
        background_tasks.add_task(_do_refresh)
    else:
        await _do_refresh()

    return {"status": "accepted", "country": country}


@router.post("/topics/inject", status_code=201)
async def inject_topic(req: InjectTopicRequest):
    """Manually inject a topic into the pool."""
    pool = get_pool(req.country)
    topic = PoolTopic(
        title   = req.title,
        summary = req.summary,
        tags    = req.tags,
        country = req.country,
        source  = "manual",
    )
    pool.inject(topic)
    return {"status": "injected", "topic": topic.to_dict()}


@router.delete("/topics", status_code=200)
async def clear_topics(country: str = "eg"):
    """Clear all topics from the pool for a country."""
    pool = get_pool(country)
    pool.clear()
    return {"status": "cleared", "country": country}


# ── Social graph endpoints ────────────────────────────────────────────────────

class GraphBuildRequest(BaseModel):
    country: str = "eg"
    seed: Optional[int] = None


@router.post("/graph/build", status_code=202)
async def build_social_graph(
    req: GraphBuildRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Build (or rebuild) the social follow graph for all personas in a country.

    Clears existing edges for the country then writes new ones derived from
    research-grounded homophily parameters in the CulturalRegister.
    Returns 202 immediately; graph is built in the background.
    """
    stmt = select(SocialPersona).where(SocialPersona.country == req.country)
    personas = (await session.execute(stmt)).scalars().all()
    if not personas:
        raise HTTPException(status_code=409, detail=f"No personas found for country '{req.country}'")

    background_tasks.add_task(_build_graph_bg, list(personas), req.country, req.seed)
    return {"status": "accepted", "country": req.country, "persona_count": len(personas)}


async def _build_graph_bg(personas: list[SocialPersona], country: str, seed: Optional[int]):
    from personae.db.session import get_session as _gs
    from sqlalchemy import delete as sa_delete

    async for session in _gs():
        try:
            # Clear existing edges for these personas
            ids = [p.id for p in personas]
            await session.execute(
                sa_delete(SocialEdge).where(SocialEdge.follower_id.in_(ids))
            )
            await session.commit()

            # Build new graph
            edges = build_graph(personas, country=country, seed=seed)

            # Bulk-insert
            for chunk_start in range(0, len(edges), 500):
                chunk = edges[chunk_start: chunk_start + 500]
                for e in chunk:
                    session.add(SocialEdge(
                        follower_id=e.follower_id,
                        following_id=e.following_id,
                        weight=e.weight,
                    ))
                await session.commit()

            logger.info("Graph build complete: %d edges for country=%s", len(edges), country)
        except Exception as exc:
            logger.exception("Graph build failed for country=%s: %s", country, exc)
            await session.rollback()


class GraphNeighboursRead(BaseModel):
    persona_id: UUID
    direction: str         # "following" | "followers"
    total: int
    neighbours: list[dict]


@router.get("/graph/{persona_id}/following", response_model=GraphNeighboursRead)
async def get_following(
    persona_id: str,
    limit: int = Query(50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    """List personas that persona_id follows, ordered by edge weight descending."""
    try:
        uid = UUID(persona_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Persona not found")

    stmt = (
        select(SocialEdge, SocialPersona)
        .join(SocialPersona, SocialPersona.id == SocialEdge.following_id)
        .where(SocialEdge.follower_id == uid)
        .order_by(SocialEdge.weight.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()

    neighbours = [
        {"id": str(p.id), "age": p.age, "gender": p.gender,
         "residence": p.residence, "weight": e.weight}
        for e, p in rows
    ]

    total_stmt = select(SocialEdge).where(SocialEdge.follower_id == uid)
    total = len((await session.execute(total_stmt)).scalars().all())

    return GraphNeighboursRead(
        persona_id=uid, direction="following", total=total, neighbours=neighbours
    )


@router.get("/graph/{persona_id}/followers", response_model=GraphNeighboursRead)
async def get_followers(
    persona_id: str,
    limit: int = Query(50, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    """List personas that follow persona_id, ordered by edge weight descending."""
    try:
        uid = UUID(persona_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Persona not found")

    stmt = (
        select(SocialEdge, SocialPersona)
        .join(SocialPersona, SocialPersona.id == SocialEdge.follower_id)
        .where(SocialEdge.following_id == uid)
        .order_by(SocialEdge.weight.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()

    neighbours = [
        {"id": str(p.id), "age": p.age, "gender": p.gender,
         "residence": p.residence, "weight": e.weight}
        for e, p in rows
    ]

    total_stmt = select(SocialEdge).where(SocialEdge.following_id == uid)
    total = len((await session.execute(total_stmt)).scalars().all())

    return GraphNeighboursRead(
        persona_id=uid, direction="followers", total=total, neighbours=neighbours
    )
