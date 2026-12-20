# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Celery task that orchestrates a full simulation run."""
import asyncio
import logging
import uuid as _uuid
from datetime import datetime

from personae.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="personae.tasks.simulation.run_simulation")
def run_simulation(self, run_id: str):
    asyncio.run(_run_async(run_id))


async def _run_async(run_id: str):
    from personae.db.session import get_session_context
    from personae.db.models import SimulationRun, Survey, Question, Response
    from personae.engine.sampler import CohortSampler
    from personae.engine.prompt_builder import PromptBuilder
    from personae.engine.llm_client import AsyncLLMClient
    from personae.engine.response_parser import ResponseParser
    from personae.engine.input_router import InputModeRouter
    from personae.grounding.wss import WorldStateService
    from personae.grounding.pcr import PCRRepository
    from personae.validation.runner import ValidationRunner
    from sqlmodel import select

    run_uuid = _uuid.UUID(run_id)

    async with get_session_context() as session:
        run = await session.get(SimulationRun, run_uuid)
        if not run:
            logger.error("Run %s not found", run_id)
            return

        run.status = "running"
        run.started_at = datetime.utcnow()
        session.add(run)
        await session.commit()

        try:
            survey = await session.get(Survey, run.survey_id)
            cohort_model = await session.get(
                __import__("personae.db.models", fromlist=["Cohort"]).Cohort, run.cohort_id
            )

            stmt = (
                select(Question)
                .where(Question.survey_id == run.survey_id)
                .order_by(Question.order)
            )
            questions = (await session.execute(stmt)).scalars().all()

            sampler = CohortSampler(cohort_model, base_seed=run.llm_config.get("seed", 42))
            personas = sampler.sample()

            wss_svc = WorldStateService()
            wss_snap = await wss_svc.get_snapshot(run.world_state_snapshot_id, session)

            # Fetch real-time topic sentiment if the survey has a subject defined
            topic_snap = await _fetch_and_store_topic_sentiment(
                survey=survey,
                cohort=cohort_model,
                wss_snap=wss_snap,
                llm_config=run.llm_config,
                session=session,
            )
            if topic_snap:
                run.topic_sentiment_snapshot_id = topic_snap.id
                session.add(run)
                await session.commit()

            pcr_repo = PCRRepository()
            input_router = InputModeRouter(run.input_mode)

            # Load CMC consumer market context (shared across all personas)
            cmc_context_str = ""
            try:
                import sys as _sys, pathlib as _pathlib
                _monorepo = str(_pathlib.Path(__file__).parents[4])
                if _monorepo not in _sys.path:
                    _sys.path.insert(0, _monorepo)
                from packages.cmc.repository import CMCRepository
                _cmc_repo = CMCRepository()
                _survey_kw = _cmc_repo.extract_survey_keywords(
                    survey_title=survey.title or "",
                    survey_description=survey.description or "",
                    question_texts=[q.text for q in questions],
                )
                cmc_context_str = _cmc_repo.get_context(
                    cohort_model.country_context or "",
                    survey_keywords=_survey_kw,
                )
            except Exception as _cmc_exc:
                logger.warning("CMC load failed (non-fatal): %s", _cmc_exc)

            # Load seasonal context (shared, pure computation — no I/O)
            seasonal_context_str = ""
            try:
                import sys as _sys3, pathlib as _pathlib3
                _monorepo3 = str(_pathlib3.Path(__file__).parents[4])
                if _monorepo3 not in _sys3.path:
                    _sys3.path.insert(0, _monorepo3)
                from packages.wss.fetchers.seasonal import get_seasonal_context
                seasonal_context_str = get_seasonal_context(cohort_model.country_context or "")
            except Exception as _sea_exc:
                logger.warning("Seasonal context failed (non-fatal): %s", _sea_exc)

            # Load trending topics (shared across all personas, fetched once per run)
            trending_context_str = ""
            try:
                import sys as _sys2, pathlib as _pathlib2
                _monorepo2 = str(_pathlib2.Path(__file__).parents[4])
                if _monorepo2 not in _sys2.path:
                    _sys2.path.insert(0, _monorepo2)
                from packages.wss.fetchers.trending import fetch_trending_topics, build_trending_prompt_block
                country_iso_for_trending = cohort_model.country_context or ""
                if country_iso_for_trending:
                    country_names_map = {
                        "EG": "Egypt", "NG": "Nigeria", "KE": "Kenya",
                        "ZA": "South Africa", "US": "United States",
                        "GB": "United Kingdom", "IN": "India", "BR": "Brazil",
                        "DE": "Germany", "MA": "Morocco", "PK": "Pakistan",
                        "GH": "Ghana", "TN": "Tunisia", "MX": "Mexico",
                        "ID": "Indonesia", "PH": "Philippines",
                    }
                    country_name_for_trending = country_names_map.get(
                        country_iso_for_trending.upper(), country_iso_for_trending
                    )
                    trending_data = await fetch_trending_topics(
                        country_iso=country_iso_for_trending,
                        country_name=country_name_for_trending,
                        llm_config=run.llm_config,
                    )
                    trending_context_str = build_trending_prompt_block(trending_data, {})
            except Exception as _trend_exc:
                logger.warning("Trending topics fetch failed (non-fatal): %s", _trend_exc)

            # Initialise health and safety repositories (persona-specific context built per-persona)
            _health_repo = None
            _safety_repo = None
            try:
                from packages.health.repository import HealthRepository
                _health_repo = HealthRepository()
            except Exception as _hr_exc:
                logger.warning("HealthRepository init failed (non-fatal): %s", _hr_exc)
            try:
                from packages.safety.repository import SafetyRepository
                _safety_repo = SafetyRepository()
            except Exception as _sr_exc:
                logger.warning("SafetyRepository init failed (non-fatal): %s", _sr_exc)
            _cultural_repo = None
            try:
                from packages.cultural_context.repository import CulturalContextRepository
                _cultural_repo = CulturalContextRepository()
            except Exception as _cr_exc:
                logger.warning("CulturalContextRepository init failed (non-fatal): %s", _cr_exc)

            for p in personas:
                session.add(p)
            await session.commit()
            for p in personas:
                await session.refresh(p)

            run.progress = {"completed": 0, "total": len(personas) * len(questions), "errors": 0}
            session.add(run)
            await session.commit()

            llm_client = AsyncLLMClient(run.llm_config)
            parser = ResponseParser()
            # Semaphore limits concurrent LLM calls; lock serialises run.progress updates
            sem = asyncio.Semaphore(3)
            progress_lock = asyncio.Lock()

            # Cache token accumulators for logging
            _total_input_tokens = 0
            _total_cache_read_tokens = 0
            _total_cache_creation_tokens = 0
            _token_lock = asyncio.Lock()

            life_profile_cache: dict = {}

            def _load_life_profile_for_persona(persona) -> dict | None:
                """Load the segment archetype for a persona using the canonical segment key."""
                import json, pathlib
                country = str(persona.attributes.get("country", cohort_model.country_context or ""))
                # Use CohortSampler._infer_segment_key for the canonical key
                segment_key = sampler._infer_segment_key(persona.attributes)
                cache_key = (country, segment_key)
                if cache_key in life_profile_cache:
                    return life_profile_cache[cache_key]
                profiles_dir = (
                    pathlib.Path(__file__).parents[4]
                    / "packages" / "life_sim" / "profiles"
                )
                path = profiles_dir / f"{country.lower()}_{segment_key}.json"
                profile = None
                if path.exists():
                    try:
                        with open(path) as f:
                            profile = json.load(f)
                    except Exception:
                        pass
                life_profile_cache[cache_key] = profile
                return profile

            async def _load_individual_profile_for_persona(persona, segment_archetype: dict | None) -> dict | None:
                """Load or generate the per-persona individual profile."""
                if not segment_archetype:
                    return None
                import sys as _sys, pathlib as _pathlib
                _monorepo = str(_pathlib.Path(__file__).parents[4])
                if _monorepo not in _sys.path:
                    _sys.path.insert(0, _monorepo)
                from packages.life_sim.individual_generator import (
                    load_cached_individual_profile,
                    generate_individual_profile,
                )
                country = str(persona.attributes.get("country", cohort_model.country_context or ""))
                segment_key = sampler._infer_segment_key(persona.attributes)
                seed = persona.seed or 0
                # Try cache first — avoid LLM call if already generated
                cached = load_cached_individual_profile(country.lower(), segment_key, seed)
                if cached:
                    return cached
                country_names = {"EG": "Egypt", "NG": "Nigeria", "KE": "Kenya",
                                 "ZA": "South Africa", "US": "United States",
                                 "GB": "United Kingdom", "IN": "India",
                                 "BR": "Brazil", "DE": "Germany"}
                country_name = country_names.get(country.upper(), country)
                return await generate_individual_profile(
                    country_iso=country.upper(),
                    country_name=country_name,
                    segment_key=segment_key,
                    attributes=persona.attributes,
                    segment_archetype=segment_archetype,
                    persona_seed=seed,
                    llm_config=run.llm_config,
                )

            async def _update_progress(completed_delta: int = 0, error_delta: int = 0):
                """Update run.progress atomically using its own session."""
                async with progress_lock:
                    async with get_session_context() as prog_session:
                        run_row = await prog_session.get(SimulationRun, run_uuid)
                        if run_row:
                            prog = dict(run_row.progress)
                            prog["completed"] += completed_delta
                            prog["errors"] += error_delta
                            run_row.progress = prog
                            prog_session.add(run_row)
                            await prog_session.commit()

            async def simulate_persona(persona):
                """Each persona gets its own DB session — safe for concurrent execution."""
                nonlocal _total_input_tokens, _total_cache_read_tokens, _total_cache_creation_tokens
                answer_history: list[dict] = []
                # Individual profile pre-warmed before gather(); just look it up.
                effective_life_profile = individual_profile_cache.get(persona.id)

                # PCR and topic data are constant across all questions for this persona
                builtin_pcr = pcr_repo.query(persona.attributes)
                pcr_entries = input_router.get_pcr_entries(builtin_pcr)
                topic_data = topic_snap.country_segments if topic_snap else None

                # Build per-persona health and safety context strings
                _persona_health_ctx = ""
                _persona_safety_ctx = ""
                attrs = persona.attributes or {}
                _p_country = attrs.get("country", cohort_model.country_context or "")
                _p_age = str(attrs.get("age", "35"))
                _p_gender = str(attrs.get("gender", ""))
                _p_residence = str(attrs.get("residence", "urban"))
                _p_education = str(attrs.get("education", ""))
                _p_wealth = str(attrs.get("wealth_tier", "lower_middle"))
                _p_seed = persona.seed or 0
                if _health_repo and _p_country:
                    try:
                        _persona_health_ctx = _health_repo.build_prompt_block(
                            country_iso=_p_country,
                            age=_p_age,
                            gender=_p_gender,
                            residence=_p_residence,
                            wealth_tier=_p_wealth,
                            persona_seed=_p_seed,
                        )
                    except Exception as _hc_exc:
                        logger.debug("Health context build failed for persona %s: %s", persona.id, _hc_exc)
                if _safety_repo and _p_country:
                    try:
                        _persona_safety_ctx = _safety_repo.build_prompt_block(
                            country_iso=_p_country,
                            gender=_p_gender,
                            age=_p_age,
                            residence=_p_residence,
                            education=_p_education,
                        )
                    except Exception as _sc_exc:
                        logger.debug("Safety context build failed for persona %s: %s", persona.id, _sc_exc)

                _persona_acquiescence_note = ""
                if _cultural_repo and _p_country:
                    try:
                        _persona_acquiescence_note = _cultural_repo.build_acquiescence_note(
                            country_iso=_p_country,
                            residence=_p_residence,
                            education=_p_education,
                            age=_p_age,
                            gender=_p_gender,
                        )
                    except Exception as _ac_exc:
                        logger.debug("Acquiescence note failed for persona %s: %s", persona.id, _ac_exc)

                # PromptBuilder is stateless — safe to reuse across questions
                builder = PromptBuilder(
                    pcr_entries=pcr_entries,
                    wss_snapshot=wss_snap,
                    topic_sentiment=topic_data,
                    life_profile=effective_life_profile,
                    cmc_context=cmc_context_str,
                    health_context=_persona_health_ctx,
                    safety_context=_persona_safety_ctx,
                    trending_context=trending_context_str,
                    seasonal_context=seasonal_context_str,
                    acquiescence_note=_persona_acquiescence_note,
                )

                async with get_session_context() as p_session:
                    for i, question in enumerate(questions):
                        # Inject per-question social desirability hint where applicable
                        _sdb_hint = None
                        if _safety_repo and _p_country:
                            try:
                                _sdb_hint = _safety_repo.get_social_desirability_flag(
                                    country_iso=_p_country,
                                    question_topic=question.text,
                                    residence=_p_residence,
                                    education=_p_education,
                                    gender=_p_gender,
                                )
                            except Exception:
                                pass
                        # Temporarily attach hint to question object (non-destructive)
                        _orig_hint = question.persona_hint
                        if _sdb_hint:
                            question.persona_hint = (
                                f"{_orig_hint}\n{_sdb_hint}" if _orig_hint else _sdb_hint
                            )
                        messages = builder.build_messages(
                            persona=persona,
                            survey=survey,
                            question=question,
                            answer_history=answer_history if i > 0 else None,
                        )
                        question.persona_hint = _orig_hint  # restore

                        async with sem:
                            try:
                                llm_resp = await llm_client.complete(messages)
                                parse_result = parser.parse(
                                    llm_resp.content, question.type, question
                                )
                                resp = Response(
                                    run_id=run_uuid,
                                    persona_id=persona.id,
                                    question_id=question.id,
                                    raw_llm_output=llm_resp.content,
                                    parsed_value={"value": parse_result.parsed_value},
                                    token_count=llm_resp.input_tokens + llm_resp.output_tokens,
                                    parse_status=parse_result.parse_status,
                                )
                                p_session.add(resp)
                                await p_session.commit()
                                answer_history.append(
                                    {
                                        "question_text": question.text,
                                        "answer": str(parse_result.parsed_value),
                                    }
                                )
                                async with _token_lock:
                                    _total_input_tokens += llm_resp.input_tokens
                                    _total_cache_read_tokens += llm_resp.cache_read_tokens
                                    _total_cache_creation_tokens += llm_resp.cache_creation_tokens
                                await _update_progress(completed_delta=1)
                            except Exception as exc:
                                logger.error(
                                    "Error persona=%s question=%s: %s",
                                    persona.id,
                                    question.id,
                                    exc,
                                )
                                await _update_progress(error_delta=1)

            # Pre-warm individual profiles serially before the survey loop.
            # This ensures cache hits during simulate_persona and avoids profile
            # generation competing with survey LLM calls for semaphore slots.
            individual_profile_cache: dict = {}
            for p in personas:
                seg_arch = _load_life_profile_for_persona(p)
                async with sem:
                    prof = await _load_individual_profile_for_persona(p, seg_arch)
                individual_profile_cache[p.id] = prof or seg_arch

            await asyncio.gather(*[simulate_persona(p) for p in personas])

            # Log prompt cache efficiency
            if _total_input_tokens:
                cache_hit_pct = _total_cache_read_tokens / _total_input_tokens * 100
                logger.info(
                    "Token usage — input: %d, cache_creation: %d, cache_read: %d "
                    "(%.1f%% of input served from cache)",
                    _total_input_tokens,
                    _total_cache_creation_tokens,
                    _total_cache_read_tokens,
                    cache_hit_pct,
                )

            run.status = "complete"
            run.completed_at = datetime.utcnow()
            session.add(run)
            await session.commit()

            validator = ValidationRunner()
            await validator.run(run_uuid, session)

        except Exception as exc:
            logger.exception("Simulation run %s failed: %s", run_id, exc)
            run.status = "failed"
            run.completed_at = datetime.utcnow()
            session.add(run)
            await session.commit()


async def _fetch_and_store_topic_sentiment(survey, cohort, wss_snap, llm_config, session):
    """
    If the survey has a subject defined, fetch real-time topic sentiment and
    persist it as a TopicSentimentSnapshot. Returns the snapshot or None.
    """
    subject = getattr(survey, "subject", None)
    if not subject or not subject.get("name"):
        return None

    from personae.db.models import TopicSentimentSnapshot
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
    from packages.wss.fetchers.topic_sentiment import fetch_topic_sentiment_for_country

    topic_name = subject["name"]
    topic_type = subject.get("type", "other")
    scope = subject.get("scope") or [cohort.country_context]
    scope = [c for c in scope if c]  # strip None

    if not scope:
        logger.warning("Survey subject '%s' has no scope — skipping topic sentiment", topic_name)
        return None

    logger.info("Fetching real-time topic sentiment for '%s' in %s", topic_name, scope)

    country_segments: dict = {}
    raw_signal_counts: dict = {}

    for country_iso in scope:
        country_name = country_iso  # fallback; could resolve from a lookup table
        structural = wss_snap.get(country_iso, {}) if wss_snap else {}

        try:
            segments = await fetch_topic_sentiment_for_country(
                topic_name=topic_name,
                topic_type=topic_type,
                country_iso=country_iso,
                country_name=country_name,
                structural_context=structural,
                llm_config=llm_config,
            )
            country_segments[country_iso] = segments
            # Aggregate raw signal counts
            raw_signal_counts[country_iso] = {
                "gdelt_articles": max(
                    (v.get("raw_signal_counts", {}).get("gdelt_articles", 0)
                     for v in segments.values()), default=0
                ),
                "reddit_posts": max(
                    (v.get("raw_signal_counts", {}).get("reddit_posts", 0)
                     for v in segments.values()), default=0
                ),
            }
        except Exception as exc:
            logger.error("Topic sentiment failed for %s/%s: %s", topic_name, country_iso, exc)

    if not country_segments:
        return None

    snapshot = TopicSentimentSnapshot(
        subject_name=topic_name,
        subject_type=topic_type,
        subject_scope=scope,
        country_segments=country_segments,
        raw_signal_counts=raw_signal_counts,
    )
    session.add(snapshot)
    await session.commit()
    await session.refresh(snapshot)
    logger.info("Topic sentiment snapshot stored: %s", snapshot.id)
    return snapshot
