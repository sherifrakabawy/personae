# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Celery task that orchestrates a post-reaction simulation job."""
import asyncio
import json
import logging
import re
import uuid as _uuid
from datetime import datetime
from typing import Optional

from personae.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)

_VALID_EMOJIS = {"like", "love", "haha", "wow", "sad", "angry", "none"}
_VALID_SENTIMENTS = {"positive", "neutral", "negative"}

# Normalise common alternative labels the LLM might emit
_EMOJI_NORMALISE = {
    "thumbs_up": "like", "thumbs up": "like",
    "heart": "love", "laugh": "haha", "surprised": "wow",
    "surprise": "wow", "cry": "sad", "crying": "sad",
}

_PLATFORM_NORMS = {
    "facebook": (
        "Facebook users often share with family. Reactions are semi-public. "
        "People are somewhat restrained on overtly political content but will share personal stories."
    ),
    "twitter": (
        "Twitter/X is higher-friction for positive reactions. Users are quick to quote-reply critically. "
        "Sharing (retweeting) is common for news and opinions you strongly agree with."
    ),
    "instagram": (
        "Instagram favours visual content. Likes are very common, comments are shorter and often emoji-heavy. "
        "Overtly political comments are rarer than on Twitter."
    ),
    "news_article": (
        "This is a news article comment section. Commenters tend to be more politically opinionated. "
        "A degree of anonymity means fewer social restraints on expressing dissent."
    ),
}


@celery_app.task(bind=True, name="personae.tasks.reactions.run_reaction_job")
def run_reaction_job(self, job_id: str):
    asyncio.run(_run_async(job_id))


async def _run_async(job_id: str):
    from personae.db.session import get_session_context
    from personae.db.models import PostReactionJob, PostReactionResult, Survey
    from personae.engine.sampler import CohortSampler
    from personae.engine.prompt_builder import PromptBuilder
    from personae.engine.llm_client import AsyncLLMClient
    from personae.grounding.wss import WorldStateService
    from personae.grounding.pcr import PCRRepository
    from sqlmodel import select

    job_uuid = _uuid.UUID(job_id)

    async with get_session_context() as session:
        job = await session.get(PostReactionJob, job_uuid)
        if not job:
            logger.error("PostReactionJob %s not found", job_id)
            return

        job.status = "running"
        job.started_at = datetime.utcnow()
        session.add(job)
        await session.commit()

        try:
            from personae.db.models import Cohort
            cohort_model = await session.get(Cohort, job.cohort_id)

            sampler = CohortSampler(cohort_model, base_seed=job.llm_config.get("seed") or 42)
            personas = sampler.sample()

            llm_client = AsyncLLMClient(job.llm_config)

            # --- Vision preprocessing (once per job) ---
            image_description = await _describe_image_if_present(job, llm_client)
            if image_description:
                job.image_description = image_description
            # Scrub base64 from DB — description is the canonical reproducibility record
            job.post_image_base64 = None
            session.add(job)
            await session.commit()

            # --- Shared grounding ---
            wss_svc = WorldStateService()
            wss_snap = await wss_svc.get_snapshot(job.world_state_snapshot_id, session)

            pcr_repo = PCRRepository()

            seasonal_context_str = ""
            try:
                import sys as _sys, pathlib as _pathlib
                _monorepo = str(_pathlib.Path(__file__).parents[4])
                if _monorepo not in _sys.path:
                    _sys.path.insert(0, _monorepo)
                from packages.wss.fetchers.seasonal import get_seasonal_context
                seasonal_context_str = get_seasonal_context(cohort_model.country_context or "")
            except Exception as exc:
                logger.warning("Seasonal context failed (non-fatal): %s", exc)

            trending_context_str = ""
            try:
                import sys as _sys2, pathlib as _pathlib2
                _monorepo2 = str(_pathlib2.Path(__file__).parents[4])
                if _monorepo2 not in _sys2.path:
                    _sys2.path.insert(0, _monorepo2)
                from packages.wss.fetchers.trending import fetch_trending_topics, build_trending_prompt_block
                country_iso_for_trending = cohort_model.country_context or ""
                if country_iso_for_trending:
                    _country_names = {
                        "EG": "Egypt", "NG": "Nigeria", "KE": "Kenya",
                        "ZA": "South Africa", "US": "United States",
                        "GB": "United Kingdom", "IN": "India", "BR": "Brazil",
                        "DE": "Germany", "MA": "Morocco",
                    }
                    _cn = _country_names.get(country_iso_for_trending.upper(), country_iso_for_trending)
                    trending_data = await fetch_trending_topics(
                        country_iso=country_iso_for_trending,
                        country_name=_cn,
                        llm_config=job.llm_config,
                    )
                    trending_context_str = build_trending_prompt_block(trending_data, {})
            except Exception as exc:
                logger.warning("Trending topics fetch failed (non-fatal): %s", exc)

            _health_repo = None
            _safety_repo = None
            _cultural_repo = None
            try:
                from packages.health.repository import HealthRepository
                _health_repo = HealthRepository()
            except Exception as exc:
                logger.warning("HealthRepository init failed (non-fatal): %s", exc)
            try:
                from packages.safety.repository import SafetyRepository
                _safety_repo = SafetyRepository()
            except Exception as exc:
                logger.warning("SafetyRepository init failed (non-fatal): %s", exc)
            try:
                from packages.cultural_context.repository import CulturalContextRepository
                _cultural_repo = CulturalContextRepository()
            except Exception as exc:
                logger.warning("CulturalContextRepository init failed (non-fatal): %s", exc)

            for p in personas:
                session.add(p)
            await session.commit()
            for p in personas:
                await session.refresh(p)

            job.progress = {"completed": 0, "total": len(personas), "errors": 0}
            session.add(job)
            await session.commit()

            sem = asyncio.Semaphore(3)
            progress_lock = asyncio.Lock()

            life_profile_cache: dict = {}

            def _load_life_profile(persona) -> dict | None:
                import json as _json, pathlib as _pl
                country = str(persona.attributes.get("country", cohort_model.country_context or ""))
                segment_key = sampler._infer_segment_key(persona.attributes)
                cache_key = (country, segment_key)
                if cache_key in life_profile_cache:
                    return life_profile_cache[cache_key]
                profiles_dir = _pl.Path(__file__).parents[4] / "packages" / "life_sim" / "profiles"
                path = profiles_dir / f"{country.lower()}_{segment_key}.json"
                profile = None
                if path.exists():
                    try:
                        with open(path) as f:
                            profile = _json.load(f)
                    except Exception:
                        pass
                life_profile_cache[cache_key] = profile
                return profile

            async def _load_individual_profile(persona, segment_archetype: dict | None) -> dict | None:
                if not segment_archetype:
                    return None
                import sys as _s, pathlib as _p
                _mr = str(_p.Path(__file__).parents[4])
                if _mr not in _s.path:
                    _s.path.insert(0, _mr)
                from packages.life_sim.individual_generator import (
                    load_cached_individual_profile,
                    generate_individual_profile,
                )
                country = str(persona.attributes.get("country", cohort_model.country_context or ""))
                segment_key = sampler._infer_segment_key(persona.attributes)
                seed = persona.seed or 0
                cached = load_cached_individual_profile(country.lower(), segment_key, seed)
                if cached:
                    return cached
                _cnames = {"EG": "Egypt", "NG": "Nigeria", "KE": "Kenya",
                           "ZA": "South Africa", "US": "United States",
                           "GB": "United Kingdom", "IN": "India", "BR": "Brazil"}
                return await generate_individual_profile(
                    country_iso=country.upper(),
                    country_name=_cnames.get(country.upper(), country),
                    segment_key=segment_key,
                    attributes=persona.attributes,
                    segment_archetype=segment_archetype,
                    persona_seed=seed,
                    llm_config=job.llm_config,
                )

            async def _update_progress(completed_delta: int = 0, error_delta: int = 0):
                async with progress_lock:
                    async with get_session_context() as prog_session:
                        job_row = await prog_session.get(PostReactionJob, job_uuid)
                        if job_row:
                            prog = dict(job_row.progress)
                            prog["completed"] += completed_delta
                            prog["errors"] += error_delta
                            job_row.progress = prog
                            prog_session.add(job_row)
                            await prog_session.commit()

            # Pre-warm individual profiles
            individual_profile_cache: dict = {}
            for p in personas:
                seg_arch = _load_life_profile(p)
                async with sem:
                    prof = await _load_individual_profile(p, seg_arch)
                individual_profile_cache[p.id] = prof or seg_arch

            # Stub Survey object — only title is used by PromptBuilder.build_system_prompt
            _survey_stub = Survey(
                id=_uuid.uuid4(),
                title="Social Media Post Reaction",
                description="You are reacting to a social media post.",
            )

            async def react_persona(persona):
                effective_life_profile = individual_profile_cache.get(persona.id)
                attrs = persona.attributes or {}
                _p_country = attrs.get("country", cohort_model.country_context or "")
                _p_age = str(attrs.get("age", "35"))
                _p_gender = str(attrs.get("gender", ""))
                _p_residence = str(attrs.get("residence", "urban"))
                _p_education = str(attrs.get("education", ""))
                _p_wealth = str(attrs.get("wealth_tier", "lower_middle"))
                _p_seed = persona.seed or 0

                _persona_health_ctx = ""
                _persona_safety_ctx = ""
                _persona_acquiescence_note = ""

                if _health_repo and _p_country:
                    try:
                        _persona_health_ctx = _health_repo.build_prompt_block(
                            country_iso=_p_country, age=_p_age, gender=_p_gender,
                            residence=_p_residence, wealth_tier=_p_wealth, persona_seed=_p_seed,
                        )
                    except Exception as exc:
                        logger.debug("Health context failed for persona %s: %s", persona.id, exc)
                if _safety_repo and _p_country:
                    try:
                        _persona_safety_ctx = _safety_repo.build_prompt_block(
                            country_iso=_p_country, gender=_p_gender, age=_p_age,
                            residence=_p_residence, education=_p_education,
                        )
                    except Exception as exc:
                        logger.debug("Safety context failed for persona %s: %s", persona.id, exc)
                if _cultural_repo and _p_country:
                    try:
                        _persona_acquiescence_note = _cultural_repo.build_acquiescence_note(
                            country_iso=_p_country, residence=_p_residence,
                            education=_p_education, age=_p_age, gender=_p_gender,
                        )
                    except Exception as exc:
                        logger.debug("Acquiescence note failed for persona %s: %s", persona.id, exc)

                builtin_pcr = pcr_repo.query(attrs)

                builder = PromptBuilder(
                    pcr_entries=builtin_pcr,
                    wss_snapshot=wss_snap,
                    life_profile=effective_life_profile,
                    health_context=_persona_health_ctx,
                    safety_context=_persona_safety_ctx,
                    trending_context=trending_context_str,
                    seasonal_context=seasonal_context_str,
                    acquiescence_note=_persona_acquiescence_note,
                )

                system_prompt = builder.build_system_prompt(persona, _survey_stub)

                # Seeded engagement gate — decides probabilistically whether this persona
                # would react/comment/share at all, before asking the LLM.
                # Base rates: ~40% react, ~12% comment, ~5% share (Facebook, sensitive topic)
                import random as _rng
                _gate = _rng.Random(_p_seed ^ hash(job_id) & 0xFFFFFF)
                _will_react = _gate.random() < 0.40
                _will_comment = _gate.random() < 0.12
                _will_share = _gate.random() < 0.05

                user_prompt = _build_reaction_user_prompt(
                    post_text=job.post_text,
                    image_description=job.image_description,
                    platform=job.platform,
                    individual_profile=effective_life_profile,
                    engagement_gate={
                        "will_react": _will_react,
                        "will_comment": _will_comment,
                        "will_share": _will_share,
                    },
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

                async with sem:
                    try:
                        llm_resp = await llm_client.complete(messages)
                        parsed = _parse_reaction(llm_resp.content)
                        result = PostReactionResult(
                            job_id=job_uuid,
                            persona_id=persona.id,
                            reaction_emoji=parsed["reaction_emoji"],
                            would_comment=parsed["would_comment"],
                            comment_text=parsed.get("comment_text"),
                            would_share=parsed["would_share"],
                            private_sentiment=parsed["private_sentiment"],
                            engagement_reason=parsed["engagement_reason"],
                            raw_llm_output=llm_resp.content,
                            token_count=llm_resp.input_tokens + llm_resp.output_tokens,
                            parse_status=parsed["parse_status"],
                        )
                        async with get_session_context() as p_session:
                            p_session.add(result)
                            await p_session.commit()
                        await _update_progress(completed_delta=1)
                    except Exception as exc:
                        logger.error("Error persona=%s job=%s: %s", persona.id, job_id, exc)
                        await _update_progress(error_delta=1)

            await asyncio.gather(*[react_persona(p) for p in personas])

            job.status = "complete"
            job.completed_at = datetime.utcnow()
            session.add(job)
            await session.commit()

        except Exception as exc:
            logger.exception("Reaction job %s failed: %s", job_id, exc)
            job.status = "failed"
            job.completed_at = datetime.utcnow()
            session.add(job)
            await session.commit()


async def _describe_image_if_present(job, llm_client) -> Optional[str]:
    """Call a vision-capable model to describe the post image. Returns None if no image."""
    url = job.post_image_url
    b64 = job.post_image_base64

    if not url and not b64:
        return None

    if b64:
        image_source = f"data:image/jpeg;base64,{b64}"
    else:
        image_source = url

    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_source}},
            {"type": "text", "text": (
                "Describe this image in 2-3 sentences. Focus on: what is shown, "
                "the mood or tone, any text visible, and what kind of social media "
                "post it is likely part of. Be concise and factual."
            )},
        ],
    }]

    try:
        resp = await llm_client.complete(messages)
        return (resp.content or "").strip() or None
    except Exception as exc:
        logger.warning("Vision image description failed (non-fatal): %s", exc)
        return None


def _build_reaction_user_prompt(
    post_text: str,
    image_description: Optional[str],
    platform: str,
    individual_profile: Optional[dict] = None,
    engagement_gate: Optional[dict] = None,
) -> str:
    image_block = ""
    if image_description:
        image_block = f"\n[Image attached: {image_description}]"

    platform_norms = _PLATFORM_NORMS.get(platform, _PLATFORM_NORMS["facebook"])
    platform_label = platform.replace("_", " ").title()

    # Extract political orientation and disposition from individual profile if available
    political_note = ""
    if individual_profile:
        orientation = individual_profile.get("political_orientation", "")
        disposition = individual_profile.get("disposition", "")
        if orientation in ("conservative", "moderate_conservative"):
            political_note = (
                "\nYour political orientation leans conservative/pro-establishment. "
                "You may see economic reforms as necessary and painful but ultimately correct — "
                "your reaction may differ from the majority who simply express hardship."
            )
        elif orientation in ("moderate_progressive", "progressive"):
            political_note = (
                "\nYour political orientation leans progressive. "
                "You are critical of policies that burden ordinary people while protecting elites."
            )
        if disposition == "resigned":
            political_note += "\nYou tend to accept hardship with resignation rather than open anger."
        elif disposition == "determined":
            political_note += "\nYou tend to push back and express your views even when difficult."

    # Economic divergence hint — public caution on govt policy even when privately critical
    divergence_hint = (
        "- On posts about government economic policy, your public reaction may be more measured "
        "than your private sentiment — Egyptians are generally cautious about appearing too critical "
        "of state decisions in public spaces, even on social media. Your reaction_emoji and "
        "private_sentiment may differ."
    )

    # Engagement gate — tells the LLM what this persona will/won't do
    gate = engagement_gate or {"will_react": True, "will_comment": True, "will_share": False}
    if not gate["will_react"]:
        gate_instruction = (
            "This persona scrolled past without reacting. "
            "Set reaction_emoji to \"none\", would_comment to false, would_share to false."
        )
    elif not gate["will_comment"] and not gate["will_share"]:
        gate_instruction = (
            "This persona reacted with an emoji but did not comment or share. "
            "Set would_comment to false and would_share to false."
        )
    elif gate["will_comment"] and not gate["will_share"]:
        gate_instruction = "This persona reacted and left a comment. Set would_share to false."
    elif gate["will_share"] and not gate["will_comment"]:
        gate_instruction = "This persona reacted and shared the post. Set would_comment to false."
    else:
        gate_instruction = "This persona reacted, commented, and shared the post."

    # Language instruction
    language_instruction = (
        "- Write comment_text in the language and register your character naturally uses. "
        "For Egyptian personas: use Egyptian colloquial Arabic (عامية مصرية) — informal, "
        "as people actually type on Facebook. Mix in English words where Egyptians naturally "
        "code-switch (e.g. 'gas', 'budget', 'wow'). Use common Egyptian expressions: "
        "يا ربنا، والله، يعني، بس، مش عارف، خلاص، الحمد لله، إيه ده. "
        "Do NOT write in formal Modern Standard Arabic (فصحى). Keep it short — 1-2 sentences max, "
        "the way people actually comment, not essay-length."
    )

    return f"""Platform: {platform_label}

You have just seen the following post on {platform_label}:

--- POST ---
{post_text}{image_block}
--- END POST ---
{political_note}
ENGAGEMENT DECISION (pre-determined): {gate_instruction}

React to this post as your character would, consistent with the engagement decision above. Reply with ONLY a valid JSON object — no preamble, no explanation, no markdown fences.

{{
  "reaction_emoji": "<like|love|haha|wow|sad|angry|none>",
  "would_comment": <true|false>,
  "comment_text": "<your comment if would_comment is true, else null>",
  "would_share": <true|false>,
  "private_sentiment": "<positive|neutral|negative>",
  "engagement_reason": "<one sentence: why you reacted this way or chose not to react>"
}}

Rules:
- reaction_emoji: what you would publicly click on the platform's reaction button. Must be consistent with the engagement decision above.
- private_sentiment: what you genuinely feel inside, independent of your public reaction.
- {divergence_hint}
- would_comment: true only if you would actually type and post. Most people read and scroll.
- {language_instruction}
- would_share: true only if you would actively repost. Reserve for posts you feel strongly enough to put on your own timeline.
- engagement_reason: one sentence specific to the post content and your character's situation.

Platform norms for {platform_label}: {platform_norms}"""


def _parse_reaction(raw: str) -> dict:
    """Parse the LLM JSON output into a validated reaction dict."""
    text = raw.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract first JSON object
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                pass

    if not data:
        return _fallback_reaction("failed")

    parse_status = "ok"

    # Normalise reaction_emoji
    emoji_raw = str(data.get("reaction_emoji", "none")).lower().strip()
    emoji = _EMOJI_NORMALISE.get(emoji_raw, emoji_raw)
    if emoji not in _VALID_EMOJIS:
        emoji = "none"
        parse_status = "fallback"

    # Normalise private_sentiment
    sentiment_raw = str(data.get("private_sentiment", "neutral")).lower().strip()
    sentiment = sentiment_raw if sentiment_raw in _VALID_SENTIMENTS else "neutral"
    if sentiment != sentiment_raw:
        parse_status = "fallback"

    # Coerce booleans
    def _to_bool(v) -> bool:
        if isinstance(v, bool):
            return v
        return str(v).lower() in ("true", "1", "yes")

    would_comment = _to_bool(data.get("would_comment", False))
    would_share = _to_bool(data.get("would_share", False))

    # comment_text
    comment_text = data.get("comment_text")
    if comment_text in (None, "null", "None", ""):
        comment_text = None
    elif isinstance(comment_text, str):
        comment_text = comment_text[:500]
    if not would_comment:
        comment_text = None

    engagement_reason = str(data.get("engagement_reason", ""))[:200]

    return {
        "reaction_emoji": emoji,
        "would_comment": would_comment,
        "comment_text": comment_text,
        "would_share": would_share,
        "private_sentiment": sentiment,
        "engagement_reason": engagement_reason,
        "parse_status": parse_status,
    }


def _fallback_reaction(parse_status: str) -> dict:
    return {
        "reaction_emoji": "none",
        "would_comment": False,
        "comment_text": None,
        "would_share": False,
        "private_sentiment": "neutral",
        "engagement_reason": "",
        "parse_status": parse_status,
    }
