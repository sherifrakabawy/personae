#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Real end-to-end inspection script.

Runs a full simulation with a live Anthropic LLM and prints a rich grounding
report showing which layers fired for each persona and what the LLM answered.

Usage:
    cd personae/apps/api
    ANTHROPIC_API_KEY=sk-ant-... conda run -n base python ../../scripts/real_e2e_inspect.py

The script sets up an in-process SQLite database, creates a survey and cohort,
runs the simulation, then prints:
  - Per-persona: demographics, PCR entries matched, WSS layers fired, life profile
  - Per-question: the full system prompt sent to the LLM + the raw response
  - Summary table: all responses side by side
"""
import asyncio
import json
import os
import sys
import tempfile
import textwrap

# ── Load .env if present (searches script dir and monorepo root) ─────────────
def _load_dotenv():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, ".env"),
        os.path.join(script_dir, "..", ".env"),
        os.path.join(script_dir, "..", "apps", "api", ".env"),
    ]
    for path in candidates:
        path = os.path.normpath(path)
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, _, v = line.partition("=")
                        os.environ.setdefault(k.strip(), v.strip())
            break

_load_dotenv()

# ── Make apps/api importable ────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_API_DIR = os.path.join(_SCRIPT_DIR, "..", "apps", "api")
sys.path.insert(0, _API_DIR)

# ── Patch DB engine to use a temp SQLite file ───────────────────────────────
import personae.db.models  # noqa: F401 — populate SQLModel metadata
import personae.db.session as _db_session
from sqlalchemy.ext.asyncio import create_async_engine

# Ensure API key is set for litellm — load from .env if needed, then verify
_api_key_val = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CUSTOM_LLM_API_KEY")
if not _api_key_val:
    raise RuntimeError(
        "ANTHROPIC_API_KEY not found in environment or .env file. "
        "Create personae/.env with: ANTHROPIC_API_KEY=sk-ant-..."
    )
print(f"[e2e] API key loaded: {_api_key_val[:20]}...")

_fd, _DB_PATH = tempfile.mkstemp(suffix=".e2e.db")
os.close(_fd)
_DB_URL = f"sqlite+aiosqlite:///{_DB_PATH}"
_test_engine = create_async_engine(_DB_URL, echo=False)
_db_session.engine = _test_engine
_db_session._rebuild_session_factory()


# ── Rich console helpers ─────────────────────────────────────────────────────

def _hr(char="─", width=88):
    print(char * width)

def _section(title: str):
    print()
    _hr("═")
    print(f"  {title}")
    _hr("═")

def _subsection(title: str):
    print()
    _hr("─")
    print(f"  {title}")
    _hr("─")

def _wrap(text: str, indent: int = 4) -> str:
    prefix = " " * indent
    return textwrap.fill(text, width=88, initial_indent=prefix, subsequent_indent=prefix)


# ── Grounding layer inspector ────────────────────────────────────────────────

def inspect_grounding(persona, pcr_entries, wss_snap, life_profile, cohort_country):
    """Print what each grounding layer contributed for this persona."""
    attrs = persona.attributes or {}

    # Layer 1 — persona
    print(f"  Layer 1 — Demographics:")
    for k, v in attrs.items():
        print(f"    {k}: {v}")

    # Layer 2 — PCR
    print(f"\n  Layer 2 — PCR behavioural priors ({len(pcr_entries)} matched):")
    if pcr_entries:
        for e in pcr_entries[:8]:
            r = float(e.get("r", 0))
            direction = "↑" if r > 0 else "↓"
            print(f"    {direction} {e.get('variable', '?')}  r={r:+.2f}  [{e.get('source', '?')}]")
    else:
        print("    (none — no PCR entries matched this persona's demographics)")

    # Layer 3 — WSS structural
    country = str(attrs.get("country", cohort_country or ""))
    wss_fired = False
    if wss_snap and country and country in wss_snap:
        cd = wss_snap[country]
        structural_keys = ["inflation", "unemployment", "gini", "gdp_growth", "consumer_confidence"]
        found = {k: cd.get(k) for k in structural_keys if cd.get(k) is not None}
        if found:
            wss_fired = True
            print(f"\n  Layer 3 — WSS structural context ({country}):")
            for k, v in found.items():
                print(f"    {k}: {v}")
            segs = cd.get("segment_sentiments", {})
            if segs:
                print(f"    segment_sentiments keys: {list(segs.keys())[:6]}")
            else:
                print("    (no segment_sentiments in fixture)")
    if not wss_fired:
        print(f"\n  Layer 3 — WSS: not fired (country='{country}', snap={'loaded' if wss_snap else 'missing'})")

    # Layer 4 — topic sentiment (only if survey has subject)
    print(f"\n  Layer 4 — Topic sentiment: (skipped — no survey subject in this run)")

    # Layer 5 — life profile
    print(f"\n  Layer 5 — Life profile: ", end="")
    if life_profile:
        arch = life_profile.get("persona_archetype", "?")
        role = life_profile.get("occupation", {}).get("role", "?")
        income = life_profile.get("occupation", {}).get("monthly_net_income_usd", "?")
        n_facts = len(life_profile.get("survey_relevant_facts", []))
        print(f"LOADED")
        print(f"    archetype: {arch}")
        print(f"    role: {role}  income: ${income}")
        print(f"    survey_relevant_facts: {n_facts}")
    else:
        print("not loaded (no disk profile for this country/segment)")


# ── Main ─────────────────────────────────────────────────────────────────────

async def main():
    from sqlmodel import SQLModel
    from personae.tasks.simulation import _run_async
    from personae.db.session import get_session_context
    from personae.db.models import (
        Survey, Question, SimulationRun, Persona, Response
    )
    from personae.engine.sampler import CohortSampler
    from personae.engine.prompt_builder import PromptBuilder
    from personae.grounding.wss import WorldStateService
    from personae.grounding.pcr import PCRRepository
    from personae.engine.input_router import InputModeRouter
    from sqlmodel import select
    import uuid

    # Create tables
    async with _test_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    # ── Survey ────────────────────────────────────────────────────────────────
    _section("SURVEY SETUP")
    async with get_session_context() as session:
        from personae.db.models import Survey as SurveyModel, Question as QuestionModel
        from personae.db.models import Cohort

        survey = SurveyModel(
            title="Financial Inclusion Survey — Egypt 2026",
            description=(
                "A survey examining attitudes towards formal financial services, "
                "trust in institutions, and barriers to financial access."
            ),
        )
        session.add(survey)
        await session.flush()

        questions = [
            QuestionModel(
                survey_id=survey.id,
                type="multiple_choice",
                text="Do you currently have an account at a bank or formal financial institution?",
                options=["Yes, actively used", "Yes, but rarely used", "No, never had one", "No, closed it"],
                order=0,
            ),
            QuestionModel(
                survey_id=survey.id,
                type="likert",
                text="How much do you trust the banking system in Egypt?",
                scale={"min": 1, "max": 5, "labels": {"1": "No trust at all", "5": "Complete trust"}},
                order=1,
            ),
            QuestionModel(
                survey_id=survey.id,
                type="open_text",
                text="What is the single biggest barrier preventing people like you from using formal financial services?",
                order=2,
            ),
        ]
        for q in questions:
            session.add(q)

        # Cohort — Nigeria, census-weighted
        cohort = Cohort(
            name="Egypt Representative Sample",
            size=100,
            sampling_strategy="census_weighted",
            country_context="EG",
            demographic_dimensions=[
                {
                    "name": "age",
                    "distribution": "categorical",
                    "categories": [
                        {"label": "18-34", "weight": 0.50},
                        {"label": "35-54", "weight": 0.33},
                        {"label": "55+",   "weight": 0.17},
                    ],
                },
                {
                    "name": "gender",
                    "distribution": "categorical",
                    "categories": [
                        {"label": "female", "weight": 0.50},
                        {"label": "male",   "weight": 0.50},
                    ],
                },
                {
                    "name": "residence",
                    "distribution": "categorical",
                    "categories": [
                        {"label": "urban", "weight": 0.43},
                        {"label": "rural", "weight": 0.57},
                    ],
                },
                {
                    "name": "education",
                    "distribution": "categorical",
                    "categories": [
                        {"label": "primary",    "weight": 0.25},
                        {"label": "secondary",  "weight": 0.50},
                        {"label": "tertiary",   "weight": 0.25},
                    ],
                },
            ],
        )
        session.add(cohort)
        await session.flush()

        run = SimulationRun(
            survey_id=survey.id,
            cohort_id=cohort.id,
            llm_config={
                "model": "claude-haiku-4-5-20251001",
                "temperature": 0.9,
                "max_tokens": 300,
                "seed": 99,
            },
            input_mode="guided",
        )
        session.add(run)
        await session.commit()
        await session.refresh(survey)
        await session.refresh(cohort)
        await session.refresh(run)
        for q in questions:
            await session.refresh(q)

        survey_id = str(survey.id)
        cohort_id = str(cohort.id)
        run_id = str(run.id)

    print(f"Survey ID : {survey_id}")
    print(f"Cohort ID : {cohort_id}")
    print(f"Run ID    : {run_id}")
    print(f"Questions : {len(questions)}")

    # ── Pre-run grounding inspection ─────────────────────────────────────────
    _section("GROUNDING LAYER INSPECTION (pre-run)")

    async with get_session_context() as session:
        cohort_obj = await session.get(
            __import__("personae.db.models", fromlist=["Cohort"]).Cohort,
            uuid.UUID(cohort_id),
        )
        sampler = CohortSampler(cohort_obj, base_seed=99)
        personas_preview = sampler.sample()

    wss_svc = WorldStateService()
    async with get_session_context() as s2:
        wss_snap = await wss_svc.get_snapshot(None, s2)
    pcr_repo = PCRRepository()
    input_router = InputModeRouter("guided")

    print(f"\nWSS fixture loaded: {'YES — ' + str(len(wss_snap)) + ' countries' if wss_snap else 'NO'}")
    pcr_repo._load()
    print(f"PCR entries loaded: {len(pcr_repo._entries)}")

    # For large cohorts only show a sample of 3 personas for grounding inspection
    import json as _json, pathlib
    sample_size = min(3, len(personas_preview))
    for i, p in enumerate(personas_preview[:sample_size], 1):
        _subsection(f"Persona {i} (sample) — {p.attributes}")
        all_pcr = pcr_repo.query(p.attributes)
        pcr_entries = input_router.get_pcr_entries(all_pcr)

        country = str(p.attributes.get("country", cohort_obj.country_context or ""))
        residence = str(p.attributes.get("residence", "urban")).lower()
        if residence not in ("urban", "rural"):
            residence = "urban"
        age = p.attributes.get("age")
        if age is not None:
            try:
                age_int = int(str(age).split("-")[0].rstrip("+"))
                age_band = "18_34" if age_int <= 34 else ("35_54" if age_int <= 54 else "55plus")
            except (ValueError, IndexError):
                age_band = "35_54"
        else:
            age_band = "35_54"
        segment_key = f"{residence}_{age_band}"
        profiles_dir = pathlib.Path(_SCRIPT_DIR) / ".." / "packages" / "life_sim" / "profiles"
        profile_path = profiles_dir / f"{country}_{segment_key}.json"
        life_profile = None
        if profile_path.exists():
            try:
                with open(profile_path) as f:
                    life_profile = _json.load(f)
            except Exception:
                pass

        inspect_grounding(p, pcr_entries, wss_snap, life_profile, cohort_obj.country_context)

    if len(personas_preview) > sample_size:
        print(f"\n  (showing {sample_size} of {len(personas_preview)} personas — grounding layers identical across segments)")

    # ── Run simulation ────────────────────────────────────────────────────────
    _section("RUNNING SIMULATION (live LLM)")
    print("Model: claude-haiku-3-5 via litellm → anthropic")
    print("This will make real API calls. Running…\n")

    await _run_async(run_id)

    # ── Results ───────────────────────────────────────────────────────────────
    _section("SIMULATION RESULTS")

    async with get_session_context() as session:
        run_obj = await session.get(SimulationRun, uuid.UUID(run_id))
        print(f"Status   : {run_obj.status}")
        print(f"Progress : {run_obj.progress}")

        from collections import Counter, defaultdict

        stmt_q = (
            select(Question)
            .where(Question.survey_id == uuid.UUID(survey_id))
            .order_by(Question.order)
        )
        question_rows = (await session.execute(stmt_q)).scalars().all()

        # Load all responses
        stmt_all_r = select(Response).where(Response.run_id == uuid.UUID(run_id))
        all_responses = (await session.execute(stmt_all_r)).scalars().all()

        # Load all personas for demographic breakdown
        stmt_p = select(Persona).where(Persona.cohort_id == uuid.UUID(cohort_id))
        persona_rows = (await session.execute(stmt_p)).scalars().all()
        persona_attrs = {p.id: p.attributes for p in persona_rows}

        # Aggregate per question
        by_question = defaultdict(list)
        for r in all_responses:
            by_question[r.question_id].append(r)

        for qi, question in enumerate(question_rows, 1):
            resps = by_question.get(question.id, [])
            _subsection(f"Q{qi}: {question.text}")
            print(f"  Type    : {question.type}")
            print(f"  Answers : {len(resps)} / {len(persona_rows)}")

            values = [r.parsed_value.get("value") for r in resps if r.parsed_value]

            if question.type == "multiple_choice":
                counts = Counter(str(v) for v in values if v is not None)
                total = sum(counts.values())
                print(f"  Distribution:")
                for opt in (question.options or []):
                    n = counts.get(opt, 0)
                    pct = 100 * n / total if total else 0
                    bar = "█" * int(pct / 2)
                    print(f"    {opt:35s} {n:5d}  {pct:5.1f}%  {bar}")

            elif question.type == "likert":
                nums = [float(v) for v in values if v is not None]
                if nums:
                    import statistics
                    mean = statistics.mean(nums)
                    stdev = statistics.stdev(nums) if len(nums) > 1 else 0
                    dist = Counter(int(v) for v in nums)
                    scale = question.scale or {}
                    print(f"  Mean    : {mean:.2f}  StdDev: {stdev:.2f}  (scale {scale.get('min',1)}–{scale.get('max',5)})")
                    print(f"  Distribution:")
                    for score in sorted(dist):
                        n = dist[score]
                        pct = 100 * n / len(nums)
                        bar = "█" * int(pct / 2)
                        label = (question.scale or {}).get("labels", {}).get(str(score), "")
                        print(f"    {score}  {label:20s} {n:5d}  {pct:5.1f}%  {bar}")

                    # Demographic breakdown of mean trust by residence
                    by_residence = defaultdict(list)
                    for r in resps:
                        if r.parsed_value:
                            try:
                                v = float(r.parsed_value["value"])
                                attrs = persona_attrs.get(r.persona_id, {})
                                by_residence[attrs.get("residence", "?")].append(v)
                            except (ValueError, TypeError, KeyError):
                                pass
                    if by_residence:
                        print(f"  By residence:")
                        for res, vals in sorted(by_residence.items()):
                            print(f"    {res:8s}  mean={statistics.mean(vals):.2f}  n={len(vals)}")

                    by_age = defaultdict(list)
                    for r in resps:
                        if r.parsed_value:
                            try:
                                v = float(r.parsed_value["value"])
                                attrs = persona_attrs.get(r.persona_id, {})
                                by_age[attrs.get("age", "?")].append(v)
                            except (ValueError, TypeError, KeyError):
                                pass
                    if by_age:
                        print(f"  By age band:")
                        for age, vals in sorted(by_age.items()):
                            print(f"    {age:8s}  mean={statistics.mean(vals):.2f}  n={len(vals)}")

            elif question.type == "open_text":
                # Show 5 sampled responses across different demographics
                sampled = resps[:5]
                print(f"  Sample responses (5 of {len(resps)}):")
                for r in sampled:
                    attrs = persona_attrs.get(r.persona_id, {})
                    demo = f"{attrs.get('gender','?')} {attrs.get('age','?')}, {attrs.get('residence','?')}, {attrs.get('education','?')}"
                    text = (r.raw_llm_output or "")[:200].replace("\n", " ")
                    print(f"    [{demo}]")
                    print(f"      {text}")

    # ── Prompt samples ────────────────────────────────────────────────────────
    _section("SAMPLE PROMPTS SENT TO LLM (first 3 calls)")
    print("  (prompt capture removed — prompts visible in simulation logs)")


    # ── Validation ────────────────────────────────────────────────────────────
    _section("VALIDATION REPORT")
    async with get_session_context() as session:
        from personae.db.models import ValidationReport
        stmt_v = select(ValidationReport).where(ValidationReport.run_id == uuid.UUID(run_id))
        val = (await session.execute(stmt_v)).scalars().first()
        if val:
            print(f"  Parse failure rate : {val.parse_failure_rate:.1%}")
            print(f"  Reliability flag   : {val.reliability_flag}")
            print(f"  Coverage score     : {val.coverage_score}")
            prov = val.grounding_provenance or {}
            cal = prov.get("calibration", {})
            if cal:
                print(f"  Calibration score  : {cal.get('overall_calibration_score', '—')}")
        else:
            print("  No validation report found.")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    await _test_engine.dispose()
    print(f"\n  DB preserved at: {_DB_PATH}")
    print("  (delete manually when no longer needed)")

    print()
    _hr("═")
    print("  DONE")
    _hr("═")


if __name__ == "__main__":
    asyncio.run(main())
