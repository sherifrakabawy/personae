# Personae

> ## ⚠️ Working prototype — work in progress
>
> Personae is an **early-stage research prototype**, not a finished product. Expect rough edges:
>
> - APIs, schemas and file layouts change without notice.
> - Only Egypt has a full grounding stack; other countries have census fixtures only.
> - Several modules (timeline engine, response distribution repository, reaction engine) are partial or unvalidated.
> - Test coverage is uneven and some scripts assume a locally generated population.
> - Nothing here has been peer-reviewed. Do not use outputs as a substitute for real survey research.
>
> Issues and pull requests are welcome, but please treat this as a sandbox rather than a stable dependency.


**Personae** (per-SO-nay) is an open-source synthetic survey simulation platform. Design a survey once, run it against a configurable population of LLM-backed synthetic agents, and receive respondent-level data in CSV, SPSS, or JSON.

Personae aims to be an open-source alternative to commercial platforms like Simsurveys, Synthetic Users, and Viewpoints.ai. It is currently a prototype.

**Licence:** AGPL v3 · **PCR data:** CC-BY 4.0

---

## Quick Start (Docker Compose)

```bash
git clone https://github.com/sherifrakabawy/personae.git && cd personae
cp .env.example .env
# Add your LLM API key to .env (OPENAI_API_KEY or ANTHROPIC_API_KEY)
docker compose up
```

API: http://localhost:8000  
Docs: http://localhost:8000/docs  
UI: http://localhost:80 (stub in v0.1)

---

## CLI Usage

```bash
pip install -e apps/api
personae run --config my_run.yaml
```

See `docs/cli.md` for a full example config.

---

## Input Modes

| Mode | Description |
|------|-------------|
| `guided` | All built-in PCR + WSS grounding enabled (default) |
| `augmented` | Built-in + researcher-provided supplements |
| `override` | Researcher replaces specific grounding components |
| `custom_only` | Researcher inputs only; built-in grounding disabled |

---

## Showcase data

This repository ships a **minimal showcase dataset** rather than a full population:

| Path | Contents |
|------|----------|
| `examples/personas/` | 6 complete Egyptian deep personas (one per governorate cluster) with a JSONL index |
| `packages/life_sim/profiles/` | 4 of the 48 Egyptian segment archetypes |
| `packages/life_sim/individual_profiles/eg/` | 4 individualised persona profiles |
| `packages/census/fixtures/`, `packages/wss/fixtures/`, `packages/pcr/`, `packages/cmc/fixtures/` | Full grounding fixtures (census, world state, psychographic priors, market context) |

The API and scripts look for personas in `output/personas_100/`. To run the showcase:

```bash
mkdir -p output && cp -r examples/personas output/personas_100
```

To generate a full population, run `scripts/gen_100_personas.py` and `scripts/gen_egypt_life_profiles_v2.py` with your own LLM key. All persona data is synthetic.

---

## Coverage Scores

Every cohort receives a **coverage score** (0–100) estimating LLM training data representation:

| Score | Label | Example populations |
|-------|-------|-------------------|
| 70–100 | High | US, UK, Germany, Japan |
| 40–69 | Medium | Brazil, India, Eastern Europe |
| 0–39 | Low | Rural Kenya/Nigeria, financially excluded groups |

Coverage scores are always visible — never hidden behind a generic interface.

---

## Key Concepts

**PCR (Psychographic Constraint Repository)** — validated empirical correlations between demographic attributes and attitudinal/behavioural variables. Entries express *probabilistic tendencies*, never deterministic rules. Licensed CC-BY 4.0.

**WSS (World State Service)** — snapshots current economic and news sentiment context per country at run start, enabling time-aware simulations and reproducibility.

---

## Contributing to the PCR

The PCR is community-maintained and CC-BY 4.0 licensed. See `docs/pcr_contributing.md` for requirements: entries must cite peer-reviewed sources, include 95% CIs, and be framed probabilistically.

---

## Architecture

See `docs/architecture.md` and `docs/methodology.md`.

## Licence

- Platform code: GNU Affero General Public License v3 (AGPL-3.0)
- PCR data (`packages/pcr/`): Creative Commons Attribution 4.0 (CC-BY 4.0)
