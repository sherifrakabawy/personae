# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Chat router — stateless Messenger-style conversation with a persona.

Endpoints:
    POST /chat/message   → single-turn reply from a persona

The caller maintains conversation history and passes it on each request.
No server-side session state is stored.
"""
import dataclasses
import os
import sys
import pathlib
import logging
from typing import Optional
from uuid import UUID

import litellm
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from personae.db.session import get_session
from personae.db.models import SocialPersona

_monorepo = pathlib.Path(__file__).parents[4]
if str(_monorepo) not in sys.path:
    sys.path.insert(0, str(_monorepo))

from packages.persona_core.schema   import PersonaProfile, FacebookProfile
from packages.persona_core.profiler import generate_facebook_profile
from packages.persona_core.voice    import build_system_prompt

litellm.drop_params = True
logger = logging.getLogger(__name__)
router = APIRouter()

_API_KEY = (
    os.environ.get("ANTHROPIC_API_KEY")
    or os.environ.get("CUSTOM_LLM_API_KEY")
    or ""
)


# ── Request / response models ─────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str = Field(..., description="user | assistant")
    content: str


class ChatRequest(BaseModel):
    # Persona spec — same fields as /personas/profile
    age: str
    gender: str
    residence: str
    education: str
    wealth_tier: str
    country: str = "eg"
    city: Optional[str] = None
    marital_status: Optional[str] = None
    occupation: Optional[str] = None
    seed: int = 42

    # Conversation state — caller sends full history each time
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Full conversation history so far, NOT including the latest user message",
    )
    message: str = Field(..., description="The latest user message")

    # Options
    model: str = Field("claude-sonnet-4-6")
    platform: str = Field("facebook_messenger")
    use_profile_cache: bool = Field(True, description="Use disk-cached FacebookProfile if available")


class ChatResponse(BaseModel):
    reply: str
    persona_name_ar: str
    persona_name_en: str
    updated_history: list[ChatMessage]


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/message", response_model=ChatResponse)
async def chat_message(req: ChatRequest):
    """
    Send a message to a persona and get a reply.

    The caller passes the full conversation history + the new user message.
    The endpoint returns the reply and the updated history (history + user msg + reply).

    This is stateless: the server holds no session.  The client owns history.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    persona = PersonaProfile(
        id          = 0,
        seed        = req.seed,
        age         = req.age,
        gender      = req.gender,
        residence   = req.residence,
        education   = req.education,
        wealth_tier = req.wealth_tier,
        country     = req.country,
        city        = req.city,
        marital_status = req.marital_status,
        occupation  = req.occupation,
    )

    # Load (or generate) the Facebook profile for richer persona voice
    try:
        fp: Optional[FacebookProfile] = await generate_facebook_profile(
            persona,
            api_key   = _API_KEY,
            model     = req.model,
            use_cache = req.use_profile_cache,
        )
    except Exception as exc:
        logger.warning("Profile generation failed, falling back to basic persona: %s", exc)
        fp = None

    system_prompt = build_system_prompt(persona, facebook_profile=fp, platform=req.platform)

    # Build message list: system + history + new user message
    messages = [{"role": "system", "content": system_prompt}]
    for msg in req.history:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": req.message})

    try:
        resp = await litellm.acompletion(
            model       = req.model,
            messages    = messages,
            temperature = 0.85,
            max_tokens  = 300,
            api_key     = _API_KEY,
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.exception("LLM call failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM error: {exc}")

    updated_history = list(req.history) + [
        ChatMessage(role="user",      content=req.message),
        ChatMessage(role="assistant", content=reply),
    ]

    return ChatResponse(
        reply             = reply,
        persona_name_ar   = fp.full_name_ar if fp else "",
        persona_name_en   = fp.full_name_en if fp else "",
        updated_history   = updated_history,
    )


# ── Persona-ID-based endpoint (used by the feed UI) ───────────────────────────

class PersonaChatRequest(BaseModel):
    """Simpler request — identify the persona by their DB UUID."""
    history: list[ChatMessage] = Field(default_factory=list)
    message: str
    model: str = Field("claude-sonnet-4-6")
    platform: str = Field("facebook_messenger")


@router.post("/persona/{persona_id}/message", response_model=ChatResponse)
async def chat_with_persona(
    persona_id: str,
    req: PersonaChatRequest,
    session: AsyncSession = Depends(get_session),
):
    """
    Send a message to a persisted SocialPersona (identified by UUID).

    Looks up the persona from the DB — no need to pass demographics.
    Uses the stored FacebookProfile if available; falls back to demographics only.
    """
    if not _API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY not configured")

    try:
        uid = UUID(persona_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Persona not found")

    row = await session.get(SocialPersona, uid)
    if not row:
        raise HTTPException(status_code=404, detail="Persona not found")

    persona = PersonaProfile(
        id             = 0,
        seed           = row.seed,
        age            = row.age,
        gender         = row.gender,
        residence      = row.residence,
        education      = row.education,
        wealth_tier    = row.wealth_tier,
        country        = row.country,
        city           = row.city,
        marital_status = row.marital_status,
        occupation     = row.occupation,
    )

    # ── Deep persona path — RAG-grounded chat ────────────────────────────────
    system_prompt: Optional[str] = None
    persona_name_ar = row.deep_persona_name or ""
    persona_name_en = row.deep_persona_name or ""

    if getattr(row, "deep_persona_id", None):
        try:
            import glob as _glob
            from packages.deep_persona.persona.schema import DeepPersona
            from packages.deep_persona.persona.rag import PersonaRAG
            from packages.deep_persona.persona.voice_deep import build_deep_chat_prompt
            import re as _re

            deep = None
            for search_dir in [_monorepo / "output" / "personas_100", _monorepo / "output" / "pilot_personas" / "mixed"]:
                if deep:
                    break
                for f in _glob.glob(str(search_dir / "**/*.json"), recursive=True):
                    p = DeepPersona.from_json(open(f, encoding="utf-8").read())
                    if p.persona_id == row.deep_persona_id and p.total_tokens() > 0:
                        if not p.name and p.identity:
                            m = _re.search(r'\*\*Name:\*\*\s*(.+)|\*\*([^*]+)\*\*,?\s+\d+\s+years', p.identity.text)
                            if m:
                                p.name = (m.group(1) or m.group(2) or "").strip()
                        if not p.name:
                            p.name = row.deep_persona_name or ""
                        deep = p
                        break

            if deep:
                logger.info("Deep persona found: %s (%s)", deep.name, deep.persona_id[:8])
                rag = PersonaRAG()
                # Inject daily world context (weather, prices, news)
                _chat_world_ctx = ""
                try:
                    from apps.api.personae.routers.feed import _get_digest_composer
                    _dc = await _get_digest_composer()
                    if _dc:
                        gov = getattr(row, "governorate", "") or "cairo"
                        club = getattr(row, "football_club", "") or ""
                        rel = (getattr(row, "religion", "") or "").lower()
                        _chat_world_ctx = _dc.for_persona(
                            governorate=gov, interests=[], demographics=[],
                            football_club=club, is_muslim="muslim" in rel,
                        ).to_prompt_context()
                except Exception:
                    pass
                # Fetch corpus + web search context (async — no blocking)
                _chat_corpus_ctx = ""
                try:
                    from packages.deep_persona.persona.voice_deep import _corpus_query_async
                    _chat_corpus_ctx = await _corpus_query_async(req.message)
                    logger.info("Chat corpus/web context: %d chars for '%s'", len(_chat_corpus_ctx), req.message[:50])
                except Exception as _corpus_exc:
                    logger.warning("Chat corpus/web search failed: %s", _corpus_exc)
                # Inject persona timeline (recent events, emotional state, memory)
                _tc_chat = ""
                try:
                    from packages.timeline.memory import PersonaMemory
                    from packages.timeline.store import TimelineStore
                    _ts = TimelineStore(_monorepo / "output" / "timeline")
                    _mem = PersonaMemory(deep.persona_id, deep.name or "", _ts, _monorepo / "output" / "memory")
                    _tc_chat = _mem.to_world_context()
                    # Also recall if message asks about recent events
                    _recall = _mem.recall(req.message)
                    if _recall:
                        _tc_chat = f"{_tc_chat}\n\n{_recall}" if _tc_chat else _recall
                except Exception:
                    pass
                _chat_ctx = f"{_chat_world_ctx}\n\n{_tc_chat}".strip() if _tc_chat else _chat_world_ctx
                system_prompt = build_deep_chat_prompt(deep, rag, conversation_topic=req.message,
                                                       world_context=_chat_ctx,
                                                       corpus_context=_chat_corpus_ctx)
                persona_name_ar = deep.name or row.deep_persona_name or ""
                persona_name_en = deep.name or row.deep_persona_name or ""
        except Exception as exc:
            logger.warning("Deep chat prompt failed for %s: %s", row.deep_persona_id, exc)

    # ── Classic fallback ──────────────────────────────────────────────────────
    if system_prompt is None:
        fp: Optional[FacebookProfile] = None
        if row.facebook_profile:
            try:
                _defaults = {
                    "full_name_ar": "", "full_name_en": "", "username": "",
                    "join_year": "", "bio": "", "avatar_color": "#999",
                    "cover_gradient": [], "about": {}, "life_events": [],
                    "recent_posts": [], "liked_pages": [], "groups": [],
                    "friends_sample": [],
                }
                fp = FacebookProfile(**{**_defaults, **row.facebook_profile})
            except Exception:
                fp = None

        if fp is None:
            try:
                fp = await generate_facebook_profile(
                    persona, api_key=_API_KEY, model=req.model, use_cache=True
                )
            except Exception as exc:
                logger.warning("Profile generation failed for persona %s: %s", persona_id, exc)

        system_prompt = build_system_prompt(persona, facebook_profile=fp, platform=req.platform)
        persona_name_ar = fp.full_name_ar if fp else persona_name_ar
        persona_name_en = fp.full_name_en if fp else persona_name_en

    messages = [{"role": "system", "content": system_prompt}]
    for msg in req.history:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": req.message})

    try:
        resp = await litellm.acompletion(
            model=req.model, messages=messages,
            temperature=0.85, max_tokens=300, api_key=_API_KEY,
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.exception("LLM call failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM error: {exc}")

    updated_history = list(req.history) + [
        ChatMessage(role="user",      content=req.message),
        ChatMessage(role="assistant", content=reply),
    ]

    return ChatResponse(
        reply             = reply,
        persona_name_ar   = persona_name_ar,
        persona_name_en   = persona_name_en,
        updated_history   = updated_history,
    )
