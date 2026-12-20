# Personae — Milestone Plan

**Last updated:** 2026-04-01

Legend: `✅ done` · `🔧 partial` · `⬜ pending`

---

## M0 — Local dev baseline

| | Task |
|---|---|
| ✅ | FastAPI app, SQLModel + aiosqlite for local dev |
| ✅ | `DEV_MODE=true` — simulations run inline via FastAPI `BackgroundTasks`, no Redis needed |
| ✅ | `config.py` — single env settings module |
| ✅ | `pytest` suite with in-memory SQLite test engine |
| ✅ | `/opt/anaconda3/bin/python` confirmed as runtime |

---

## M1 — Core simulation engine

| | Task |
|---|---|
| ✅ | Survey + Question models and CRUD API |
| ✅ | Cohort + Persona models |
| ✅ | `CohortSampler` — seeded, reproducible, census-weighted sampling |
| ✅ | Age-band string parsing (`"55+"`, `"18-34"` → numeric range) |
| ✅ | `ResponseParser` — all 9 question types incl. negative NPS fix |
| ✅ | `AsyncLLMClient` via litellm |
| ✅ | `SimulationRun` lifecycle (queued → running → complete/failed) |
| ✅ | Per-question `Response` persistence |
| ✅ | Progress tracking (`completed/total/errors`) |
| ✅ | WebSocket progress endpoint (`/runs/{id}/progress`) |

---

## M2 — Grounding stack (5 layers)

### Layer 1 — Demographic persona
| | |
|---|---|
| ✅ | Persona attributes + `enrichment_text` auto-generated from cohort dimensions |
| ✅ | Life profile enrichment replaces thin text when profile is cached |

### Layer 2 — PCR (behavioural priors)
| | |
|---|---|
| ✅ | YAML corpus structure + schema |
| ✅ | `financial_behaviour.yaml` — 3 Findex 2022 entries |
| ✅ | `institutional_trust.yaml` — 8 entries (WVS, Afrobarometer, Pew, Edelman) |
| ✅ | `social_trust.yaml` — 8 entries (WVS, ESS Round 10, Putnam) |
| ✅ | `religiosity.yaml` — 8 entries (WVS, Norris & Inglehart, Afrobarometer) |
| ✅ | `nationalism.yaml` — 8 entries (WVS, ESS, Inglehart & Norris) |
| ✅ | `PCRRepository.query()` — demographic matching |
| ✅ | `InputModeRouter` — guided / augmented / override / custom_only |
| ⬜ | Hofstede cultural dimensions entries |
| ⬜ | Moral Foundations Theory entries |
| ⬜ | Political engagement / civic behaviour (ESS/WVS) |
| ⬜ | Health behaviour (WHO / Lancet) |
| ⬜ | Media consumption patterns |
| ⬜ | Consumer behaviour / brand preference |

### Layer 3 — WSS (structural economic context)
| | |
|---|---|
| ✅ | `WorldStateSnapshot` model + `WorldStateService` |
| ✅ | Fixture snapshot covering 8 countries |
| ✅ | Structural indicators (inflation, unemployment, Gini, GDP growth, consumer confidence) |

### Layer 4a — Ambient segment sentiment
| | |
|---|---|
| ✅ | `SegmentSentiment` schema — 8 Plutchik-derived emotion dimensions |
| ✅ | `llm_synthesis.py` — LLM-synthesised sentiment per segment |
| ✅ | `segment_matcher.py` — 4-level fuzzy matching |
| ✅ | Confidence-gated low-signal caveat in prompt |
| ✅ | Fixture snapshot with segment sentiments for 8 countries |

### Layer 4b — Topic sentiment (real-time)
| | |
|---|---|
| ✅ | `SurveySubject` schema on Survey model |
| ✅ | `fetch_gdelt_topic_news()` — GDELT DOC 2.0, free |
| ✅ | `fetch_reddit_topic_posts()` — Reddit JSON search |
| ✅ | LLM synthesis → `TopicSentimentSnapshot`, stored per run |
| ✅ | Injected as Layer 4 block in `PromptBuilder` |

### Layer 5 — Segment life profile (simulated world)
| | |
|---|---|
| ✅ | `SegmentLifeProfile` Pydantic schema (housing, occupation, budget, routine, consumption, digital/social, health, calendar, aspirations) |
| ✅ | `generator.py` — 9-step multi-step LLM pipeline, disk-cached |
| ✅ | `SegmentLifeProfile` SQLModel DB table |
| ✅ | `CohortSampler` loads cached profile, applies ±20% income variation per persona |
| ✅ | `PromptBuilder` Layer 5 — injects narrative + `survey_relevant_facts` |
| ✅ | Simulation task passes life profile to `PromptBuilder` |
| ✅ | `POST /life-profiles/generate` — background generation API |
| ✅ | `GET /life-profiles/` + `GET /life-profiles/{country}/{segment}` |
| ✅ | `personae generate-profiles` CLI command |
| ✅ | `personae list-profiles` CLI command |
| ✅ | Unit tests for generator (mocked LLM) |

---

## M3 — Validation & calibration

| | Task |
|---|---|
| ✅ | `ValidationRunner` — computes and persists `ValidationReport` per run |
| ✅ | `parse_failure_rate` and `inter_agent_variance` metrics |
| ✅ | `CoverageScorer` — LLM training data coverage estimate per country |
| ✅ | RDR schema (`packages/rdr/schema.py`) — `RDREntry`, `RDRDistribution` |
| ✅ | `RDRRepository` — YAML-backed, fuzzy topic+country+demographic query |
| ✅ | `rdr/domains/political_trust.yaml` — 5 entries (Pew, Afrobarometer, YouGov) |
| ✅ | `rdr/domains/financial_inclusion.yaml` — 5 entries (Findex, FinAccess, Edelman, Fed) |
| ✅ | Calibration pipeline (`calibration.py`) — JS divergence (categorical) + normalised Δmean (numeric) |
| ✅ | `calibration_score` stored in `ValidationReport`, surfaced in validation API |
| ✅ | `reliability_flag` logic incorporating calibration score |
| ⬜ | RDR expansion: consumer sentiment, media trust, health, environmental attitudes |
| ⬜ | Calibration dashboard view in results API |

---

## M4 — Exports

| | Task |
|---|---|
| ✅ | `GET /runs/{id}/results` — JSON + CSV (Accept header) |
| ✅ | `GET /runs/{id}/export/csv` — long-format with demographics |
| ✅ | `GET /runs/{id}/export/csv-wide` — SPSS-ready wide format, variable labels in row 2 |
| ✅ | `GET /runs/{id}/export/json` — full structured snapshot (run + survey + personas + validation) |
| ✅ | `GET /runs/{id}/validation` — validation report API |
| ⬜ | SPSS `.sav` binary export |
| ⬜ | Excel `.xlsx` export |

---

## M5 — Developer experience & containerisation

| | Task |
|---|---|
| ✅ | `personae run --config` CLI end-to-end |
| ✅ | `personae generate-profiles` CLI |
| ✅ | `personae list-profiles` CLI |
| ⬜ | `personae status {run_id}` CLI — poll run progress from terminal |
| ⬜ | Docker Compose (API + Celery + Redis + Postgres) |
| ⬜ | Alembic migrations |
| ⬜ | UI stub → basic run dashboard |

---

## Test coverage

| File | Tests | Status |
|---|---|---|
| `test_sampler.py` | 7 | ✅ |
| `test_response_parser.py` | — | ✅ |
| `test_prompt_builder.py` | — | ✅ |
| `test_pcr.py` | — | ✅ |
| `test_rdr.py` | 13 | ✅ |
| `test_life_profile_generator.py` | 4 | ✅ |
| `test_api_surveys.py` | — | ✅ |
| `test_api_runs.py` | — | ✅ |
| **Total** | **55 passing** | |

---

## Immediate next priorities (suggested order)

1. **`personae status {run_id}` CLI** — poll run progress without opening the browser
2. **PCR expansion** — Hofstede, Moral Foundations Theory, health behaviour, consumer behaviour
3. **RDR expansion** — consumer sentiment, environmental attitudes, media trust
4. **Alembic migrations** — replace `create_all` with proper migration history before adding more tables
5. **Docker Compose** — containerise for easy sharing/deployment
