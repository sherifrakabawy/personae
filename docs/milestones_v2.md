# Personae — Milestone Plan v2 (Deep Persona Model)

**Last updated:** 2026-04-05

Legend: `✅ done` · `🔧 in progress` · `⬜ pending` · `🚫 blocked`

---

## Overview

```
M1: Data Foundation        M2: Deep Persona Files     M3: World Feed + Env Metrics
(4–6 weeks)                (4 weeks)                  (3 weeks)
[can run in parallel ──────────────────────────────► ]

                           M2.5: RDR                  M3.5: Visual Interpreter
                           (2 weeks)                  (2 weeks)
                           [after M1 surveys]         [parallel with M4]

M4: Daily Timeline         M5: RAG Reaction Engine    M6: Product Layer
(3 weeks)                  (4 weeks)                  (4 weeks)
[depends on M3]            [depends on M2+M2.5+M4]    [depends on M5]
```

Total: ~6 months to working, externally validated product.
M1 and M3 can run in parallel. M2.5 (RDR) slots after M1 survey data.
M3.5 (Visual Interpreter) runs in parallel with M4.

---

## M1 — Data Foundation
*Goal: replace every guessed distribution with a real one*

### 1a. Census & Survey Data

| | Task | Source | Validation |
|---|---|---|---|
| ⬜ | Download Arab Barometer Egypt waves 1–7 | arabbarometer.org (free) | Coverage check: all 400+ questions parsed |
| ⬜ | Download World Values Survey Egypt waves | worldvaluessurvey.org | Cross-ref with Arab Barometer on overlapping questions |
| ⬜ | Download CAPMAS census microdata | capmas.gov.eg | Marginal totals match published census |
| ⬜ | Download Afrobarometer Egypt rounds | afrobarometer.org | |
| ⬜ | Collect Pew Research Egypt data (religion) | pewresearch.org | |

### 1b. IPF Distribution Engine

| | Task | Validation |
|---|---|---|
| ⬜ | Define all marginal distributions (religion, age, gender, residence, education, occupation, governorate, religiosity, political orientation) | Each marginal within 0.5% of source |
| ⬜ | Encode known correlations as hard constraints (Christian→urban, education↔political, etc.) | All constraints respected in output |
| ⬜ | Build IPF engine — generates 10K calibrated demographic vectors | IPF convergence test: all marginals within 0.5% |
| ⬜ | Assign population weights to each vector | Weights sum to 1.0 |
| ⬜ | Validate: no impossible joint distributions | Zero impossible combinations |

### 1c. Social Media Scraping Infrastructure

| | Task | Tool |
|---|---|---|
| ⬜ | Apply for Meta Content Library API access | meta.com/research (2–4 week wait) |
| ⬜ | Apply for Twitter Academic API access | developer.twitter.com |
| ⬜ | Set up Apify Facebook page scraper (top 100 pages: football, celebrity, news, religion) | Apify |
| ⬜ | Set up YouTube Data API scraper for Egypt trending | YouTube Data API (free, 10K units/day) |
| ⬜ | Collect 30-day post + engagement data for all 100 pages | |

### 1d. Cultural Atlas Builder — LLM-Generated Approach

*Original plan required scraping Facebook/YouTube engagement data (blocked on API access).
Revised approach: use LLM (Claude Opus) to generate conditional cultural distributions
grounded in its training data on Egyptian social media, validated against known benchmarks.*

| | Task | Validation |
|---|---|---|
| ⬜ | Design Cultural Atlas JSON schema: dimension × demographic_bucket → probability distribution | Schema covers all cultural dimensions |
| ⬜ | Prompt Opus to generate P(football_club \| age, gender, governorate) with citations | Ahly/Zamalek ratio matches YouGov 2019 ±5% |
| ⬜ | Generate P(music_taste \| age, wealth_tier): mahraganat, pop, tarab, trap, nasheed | Mahraganat dominance in low-income youth confirmed |
| ⬜ | Generate P(media_diet \| age, education): TV channels, Facebook pages, YouTube, TikTok | Facebook dominant overall, TikTok dominant 18-24 |
| ⬜ | Generate P(celebrity_following \| age, gender): actors, singers, athletes, religious figures | Amr Diab + Salah in top-3 cross-demographic |
| ⬜ | Generate P(TV_shows \| age, gender): Ramadan series, Turkish dubbed, Netflix, classic films | Turkish series dominant with women 30+ confirmed |
| ⬜ | Generate conditional co-occurrence rules (e.g. Ahly fan → more likely to follow Aboutrika) | No contradictory co-occurrences |
| ⬜ | Validate all distributions against Arab Barometer media questions where overlap exists | MAE < 5% on overlapping questions |
| ⬜ | Web-search validation: spot-check 10 distributions against recent Egyptian survey/article data | 8/10 distributions confirmed by external source |
| ⬜ | Produce `packages/cultural_atlas/egypt_v1.json` | All dimensions populated, sums to 1.0 |
| ⬜ | Integrate into persona generator: replace uniform random with atlas-conditioned sampling | Persona cultural coherence test passes |

**Why LLM-generated works here:** The cultural distributions we need (who watches what, who follows whom) are widely discussed in Egyptian media and social media — exactly the kind of data LLMs absorb during training. The risk is recency (training data lag), mitigated by web-search validation step.

**Estimated cost:** ~$20 in Opus calls for generation + validation.
**Estimated time:** 1 week.

### M1 Validation Gates (must pass before M2)

**Calibration tests (automated):**
```
✓ Ahly/Zamalek ratio: matches YouGov 2019 ±5%  (Ahly ~37%, Zamalek ~31%)
✓ Religiosity distribution: matches Arab Barometer Wave 7 ±3%
✓ Urban/rural split: 57/43 ±1%
✓ Christian population: 9–11% of total, 80%+ urban
✓ Age distribution: matches UN Egypt population pyramid ±2%
✓ Education × political orientation: matches Arab Barometer cross-tabs
✓ Trust in army: ~75% positive (Arab Barometer)
```

**Human evaluation (blocking):**
```
- Show 10 random demographic vectors to an Egyptian researcher
- Pass: zero impossible combinations rated by reviewer
- Cultural Atlas review: distributions feel like Egypt
```

**Red flags that block M2:**
```
✗ Any demographic combination that should exist has zero personas
✗ Cultural atlas contradicts known data by >10%
✗ Impossible joint distributions present (e.g. rural + very_high_income > 2%)
```

---

## M2 — Deep Persona Files
*Goal: each persona is a specific, irreconcilable individual*

### 2a. Schema & Generator

| | Task |
|---|---|
| ⬜ | Design full persona file schema (all sections: identity, history, relationships, beliefs, opinions, tastes, media_diet, emotional_profile, speech_patterns) |
| ⬜ | Design personal calendar schema (religious, work, family, personal) |
| ⬜ | Build persona file generator prompt (Claude Opus, conditioned on demographic + cultural vector) |
| ⬜ | Generate 50 pilot personas |
| ⬜ | Human review of 20 pilot personas against quality criteria |
| ⬜ | Iterate prompt until quality gates pass |
| ⬜ | Generate full 10K persona files (one-time batch, Claude Opus) |

### 2b. Storage & Indexing

| | Task |
|---|---|
| ⬜ | Set up per-persona directory structure |
| ⬜ | Build vector embeddings for each persona file (sentence-transformers) |
| ⬜ | Set up ChromaDB (or pgvector) for semantic search |
| ⬜ | Build memory index per persona (significant_events, opinions_stated, relationships) |
| ⬜ | Migrate existing SocialPersona DB to reference deep files |

### M2 Validation Gates (must pass before M3/M5)

**Unit tests:**
```
✓ All required sections present in every file
✓ Minimum token count per section
✓ No section is a copy-paste of another persona's section (cosine similarity < 0.7)
✓ Cultural references are Egypt-specific, not generic Arab
✓ Dialect markers present in speech_patterns
```

**Calibration tests:**
```
✓ Opinion distribution across 500 personas matches Arab Barometer
  on questions where data exists
✓ Trust in army across all personas: ~75% positive ±5%
✓ No single topic dominates >30% of reactions across all personas
  (the economic hardship test — MUST pass)
```

**Homogenization test (automated):**
```python
# Take 100 random persona pairs
# Ask LLM: do these two react identically to:
#   bread price increase / Ahly winning / religious fatwa / political arrest
# Pass: <10% of pairs give near-identical reactions (cosine similarity > 0.85)
```

**Human evaluation (blocking):**
```
- Show 5 persona files to 3 Egyptian reviewers (different backgrounds)
- Q1: "Do you know someone like this in real life?" (pass: 4/5)
- Q2: "What would this person say about [recent news]?" — check against generated reaction
- Q3: "Anything fake or contradictory?" (pass: no blocking contradictions)
- Pass threshold: 4/5 personas rated "believable" by 2/3 reviewers
```

**Red flags that block M5:**
```
✗ Persona files feel like ChatGPT descriptions, not real people
✗ Economic hardship appears as dominant trait in >50% of personas
✗ Cultural references are generic pan-Arab, not specifically Egyptian
✗ Any two personas have >70% overlap in opinions section
```

---

## M3 — World Feed Pipeline
*Goal: the real world enters the simulation every day*

### 3a. Daily Environmental Metrics

| | Task | Source | Frequency |
|---|---|---|---|
| ⬜ | Weather per governorate: temp, humidity, dust/khamsin, precipitation | Open-Meteo API (free) | Daily |
| ⬜ | Commodity prices: bread, tomatoes, onions, oil, chicken, rice, fuel | Market scraper (EGX, local sites) | Daily |
| ⬜ | USD/EGP exchange rate | CBE scraper | Daily |
| ⬜ | Power cut schedule per area | EEHC scraper | Daily |
| ⬜ | Traffic congestion index (Cairo, Alex, other major cities) | Google Maps API / Waze | Daily |
| ⬜ | Football match results (CSL + African competitions) | API-Football (free tier) | Match days |
| ⬜ | Environmental metric classifier: route each metric to affected persona segments | — | — |

### 3b. News & Events Feed

| | Task | Source |
|---|---|---|
| ⬜ | RSS aggregator: Al-Masry Al-Youm, Youm7, BBC Arabic, Egypt Independent | feedparser |
| ⬜ | YouTube Egypt trending scraper (top 10 videos + categories) | YouTube Data API |
| ⬜ | TikTok Egypt trending scraper | Apify |
| ⬜ | Google Trends Egypt daily (pytrends) | pytrends |
| ⬜ | Al-Azhar official statements scraper | Playwright |
| ⬜ | Egyptian government announcements scraper (price changes, holidays) | Playwright |
| ⬜ | Governorate-level news (regional Facebook groups top posts) | Apify |
| ⬜ | Regional news sources per governorate (local Facebook pages, regional outlets) | Apify / feedparser |

### 3c. X (Twitter) Feed

| | Task | Source |
|---|---|---|
| ⬜ | Egypt trending topics scraper (top 30 hashtags + top tweets each) | X API v2 / Apify |
| ⬜ | Egyptian political/media accounts tracker (100 key accounts, daily posts) | X API v2 |
| ⬜ | Quote-tweet + reply sentiment per trending topic | X API v2 |
| ⬜ | Localized X trends: Cairo vs. Alex vs. Upper Egypt vs. Delta (geo-tagged posts) | X API v2 geo search |
| ⬜ | Arabic hashtag normalizer (collapse \u200E#الاهلي / #الأهلي / #Al_Ahly variants) | custom |
| ⬜ | Cross-platform topic linker: match X trends to Facebook + news topics | semantic similarity |

### 3d. Facebook Daily Social Feed

| | Task |
|---|---|
| ⬜ | Facebook top-10 posts/day per segment (football, celebrity, news, religion, politics) |
| ⬜ | Reaction type distribution per post (like/love/haha/wow/sad/angry) |
| ⬜ | Top comments per post (for sentiment + dialect analysis) |
| ⬜ | Group-level posts for regional groups (per governorate) |
| ⬜ | Localized page tracking: governorate-specific pages (e.g. زملكاوية أسيوط, أخبار الدقهلية) |

### 3e. Daily Hot Topics Engine

| | Task |
|---|---|
| ⬜ | Cross-platform topic merger: unify trending from X, Facebook, YouTube, news RSS into topic clusters |
| ⬜ | Topic deduplication + canonical naming (Arabic + English slug) |
| ⬜ | National hot topics: top 20 topics ranked by cross-platform reach + velocity |
| ⬜ | Regional hot topics: top 10 per region (Cairo, Alex, Delta, Canal, Upper Egypt, Sinai/frontier) |
| ⬜ | Governorate-level topics: top 5 per governorate (from local Facebook groups + geo-tagged X + regional news) |
| ⬜ | Per-topic metadata: category, emotional valence, affected demographics, platform breakdown, lifespan estimate |
| ⬜ | Persona relevance scorer: rank topics per persona based on media_diet + beliefs + location + interests |
| ⬜ | Hot topic decay model: track topic lifecycle (emerging → peak → declining → dead) |
| ⬜ | Daily hot topics JSON output: `hot_topics/YYYY-MM-DD.json` with national + regional + governorate layers |

### 3f. Event Classification Pipeline

| | Task |
|---|---|
| ⬜ | Event type classifier (economic, political, security, religious, sports, entertainment, weather, regional, global) |
| ⬜ | Emotional valence tagger (positive / negative / ambiguous) |
| ⬜ | Intensity scorer (local noise → national crisis scale) |
| ⬜ | Duration classifier (one-day vs. ongoing) |
| ⬜ | Demographic relevance scorer (per event → per segment) |
| ⬜ | Deduplication across sources |

### 3e. Annual Egyptian Calendar

| | Task |
|---|---|
| ⬜ | Build official Egyptian national holiday calendar (2026+) |
| ⬜ | Build Islamic calendar integration (Ramadan, Eid dates auto-calculated) |
| ⬜ | Build school year calendar (term dates, exam periods) |
| ⬜ | Build football season calendar (CSL fixtures, African tournaments) |
| ⬜ | Build seasonal rhythm modifiers (summer, Ramadan, winter) |

### 3f. Country Context Updater

| | Task | Frequency |
|---|---|---|
| ⬜ | Structural baseline updater (World Bank/IMF indicators) | Quarterly |
| ⬜ | National mood aggregator (X + Facebook comment sentiment) | Daily |
| ⬜ | Hyperlocal context updater (governorate-level sentiment) | Weekly |

### M3 Validation Gates

**Unit tests:**
```
✓ RSS pulls completing daily without failure
✓ Every event has valid type/valence/intensity/relevance_scores
✓ No duplicate events across sources
✓ Football events relevance: near-zero for non-fans, near-1.0 for fans
✓ X feed scraper returns ≥20 trending topics daily
✓ Hot topics JSON has national + all 6 regional + all 27 governorate layers
✓ Cross-platform topic merger links ≥60% of X trends to a Facebook or news equivalent
✓ Governorate-level hot topics differ from national list (localization test)
```

**Calibration tests (retrospective — run on past 30 days):**
```
✓ Event log matches what actually happened in Egypt
✓ X trending and RSS cover same major events
✓ Country mood vector moves in expected direction after known events
✓ Regional hot topics reflect actual local events (e.g. Upper Egypt flood → top topic in Aswan/Qena, not Cairo)
✓ Topic lifecycle: ≥80% of topics correctly classified as emerging/peak/declining
```

**Human evaluation:**
```
- Show an Egyptian the hot topics for yesterday (national + their governorate)
- "Does this match what you saw on Egyptian social media?"
- "Is anything important missing?"
- "Do the local topics feel local, or just copies of the national list?"
- Pass: no major events missing, localized topics are genuinely local
```

---

## M2.5 — RDR (Response Distribution Repository)
*Goal: ground reactions in what Egyptians actually say on specific topics*

| | Task | Source |
|---|---|---|
| ⬜ | Design RDR schema: question_topic × demographic_bucket → distribution + confidence + vintage | — |
| ⬜ | Ingest Arab Barometer Wave 7 (2022) — 400+ questions, Egypt sample | arabbarometer.org |
| ⬜ | Ingest World Values Survey Wave 7 Egypt | worldvaluessurvey.org |
| ⬜ | Ingest Pew Research Egypt religion & politics datasets | pewresearch.org |
| ⬜ | Ingest HIECS 2019/20 consumption patterns | CAPMAS |
| ⬜ | Build topic matcher: given a stimulus, find closest RDR entries | semantic similarity |
| ⬜ | Build soft prior injector: format matching distribution as prompt constraint | — |
| ⬜ | Confidence-gated: only inject if confidence ≥ 0.4 and vintage ≤ 4 years | — |

### M2.5 Validation Gates
```
✓ Injected prior matches known Arab Barometer result on test topics (trust in army, religion)
✓ Reactions shift measurably toward empirical distribution when prior is injected
✓ No prior injected for topics with confidence < 0.4
```

---

## M3.5 — Visual Content Interpreter ("Eyes")
*Goal: personas react to what they see, not just what they read*

Runs inline at reaction time — no separate pipeline needed.

| | Task |
|---|---|
| ⬜ | Image interpreter: call Claude Vision / GPT-4o with structured extraction prompt |
| ⬜ | Extract: subject, setting, emotional tone, text overlays, meme template, political/religious symbols |
| ⬜ | Video interpreter: ffmpeg keyframe sampling + Whisper Arabic transcription |
| ⬜ | Extract from video: speaker tone, dialect, content summary, visual setting |
| ⬜ | Produce structured `VisualContext` object passed into RAG query alongside text |
| ⬜ | Class-aware reaction calibration: irony/satire detection weighted by wealth_tier |

### M3.5 Validation Gates
```
✓ Persona reacting to a meme produces different output than same text without image
✓ Religious symbol in image triggers appropriate response from devout persona
✓ Satirical image correctly identified as non-literal by upper-middle class personas
✓ Video dialect extraction: identifies speaker as Upper Egyptian vs. Cairene
```

---

## M4 — Daily Timeline Engine
*Goal: every persona lives through each day*

### 4a. Daily Digest Composer

| | Task |
|---|---|
| ⬜ | Per-persona world event filter (relevance × media diet) |
| ⬜ | Per-persona social media feed simulator (echo chamber score filtering) |
| ⬜ | YouTube/TikTok consumption simulator (based on media diet) |
| ⬜ | WhatsApp amplification model (viral FB content → family group exposure) |
| ⬜ | Personal stochastic event generator (per-persona conditioned probabilities) |
| ⬜ | Calendar event checker (religious, work, family, personal) |
| ⬜ | Seasonal rhythm modifier applier |
| ⬜ | Country context ambient prior injector |
| ⬜ | Emotional state calculator (weighted arithmetic — no LLM) |
| ⬜ | Day record writer (history/YYYY-MM-DD.json) |
| ⬜ | Emotional trajectory updater (30-day rolling average) |
| ⬜ | Significant event detector + memory index updater |

### 4b. Cron Job

| | Task |
|---|---|
| ⬜ | APScheduler daily job at 06:00 Cairo time |
| ⬜ | Async batch processing (10K personas, should complete in <5 minutes) |
| ⬜ | Error handling + alerting for failed persona updates |
| ⬜ | Daily run log (how many personas updated, events processed) |

### M4 Validation Gates

**Unit tests:**
```
✓ Every persona has exactly one day record per day (no gaps, no duplicates)
✓ Emotional state bounded [-1.0, 1.0]
✓ No "went to work" on official holidays
✓ Ramadan modifiers active on correct dates
✓ No two personas have identical day record on same day
```

**Calibration tests:**
```
✓ After Eid: average emotional state measurably more positive than week before
✓ After major price increase: low-income personas show higher anxiety than high-income
✓ Ahly match days: Ahly fans show correlated emotional shifts
✓ Ramadan: social_media_session_duration increases for high-religiosity personas
```

**Longitudinal coherence test:**
```
- Print 30-day emotional trajectory graphs for 10 personas
- Show to Egyptian reviewer: "Do these life patterns feel real?"
- Do spikes align with real events?
- Does baseline gradually shift over weeks? (it must — emotional inertia)
- Pass: reviewer rates 8/10 trajectories as "plausible"
```

---

## M5 — RAG Reaction Engine
*Goal: reactions grounded in personal history, not LLM improvisation*

### 5a. Retrieval Layer

| | Task |
|---|---|
| ⬜ | Semantic search over persona profile (ChromaDB / pgvector) |
| ⬜ | Recent 7-day history always-include window |
| ⬜ | Significant event memory retrieval |
| ⬜ | Context assembler: recent history + top-k profile chunks + today's emotional state + country context |
| ⬜ | Context budget manager (stay within LLM context limit) |

### 5b. Reaction Generation

| | Task |
|---|---|
| ⬜ | Rewrite reaction generation prompt: react only through retrieved context |
| ⬜ | Grounding enforcement: system prompt prohibits inventing traits |
| ⬜ | Reaction-to-history writer: significant reactions appended to memory |
| ⬜ | Dialect enforcement: speech_patterns section constrains output register |

### M5 Validation Gates

**Homogenization elimination test (core gate):**
```python
BENCHMARK_CONTENT = [
    "حكومة ترفع سعر الخبز",
    "الأهلي بطل أفريقيا",
    "فتوى جديدة من الأزهر",
    "اعتقال معارض سياسي",
    "موجة حر شديدة في الصعيد",
]
# For each: sample 100 personas, generate reactions
# Cluster by semantic similarity
# Pass: ≥5 distinct clusters, no cluster >25% of reactions
```

**Grounding test:**
```python
# Every substantive claim in reaction must be traceable to retrieved chunks
# Pass: >70% of claims traceable
# Fail signal: LLM invents economic hardship not in retrieved context
```

**Before/after comparison:**
```
- 20 content items through old engine vs. new RAG engine
- Show both sets to Egyptian reviewer (blind)
- Pass: RAG preferred in >15/20 cases
```

---

## M6 — Aggregation & Product Layer
*Goal: "What would Egypt think?" as a working product*

### 6a. Aggregation Engine

| | Task |
|---|---|
| ⬜ | Reactions × population weights → national distribution |
| ⬜ | Demographic segment breakdown (age, gender, region, religion, class) |
| ⬜ | Confidence interval calculator |
| ⬜ | Trend over time (reaction to same topic across different dates) |

### 6b. Product UI

| | Task |
|---|---|
| ⬜ | "Submit anything for Egypt's verdict" input interface |
| ⬜ | Result card generator (shareable visual with segment breakdown) |
| ⬜ | Reaction feed (showing individual persona reactions with demographics) |
| ⬜ | Historical query browser |

### M6 Validation Gates — Ground Truth Calibration

**This is the ultimate test. Topics where real polling data exists:**

```
Arab Barometer: "Do you trust the army?"
  Real: ~75% trust → Simulation must match ±5%

Arab Barometer: "Is religion important in your life?"
  Real: ~95% yes → Simulation must match ±3%

Arab Barometer: "Satisfaction with government economic performance"
  Real: check latest wave → Simulation must match ±7%

YouGov: Egyptian celebrity popularity ranking
  Real: Amr Diab leads → Simulation must match top-3 ranking

Pass threshold: all 4 benchmark topics within tolerance
```

**Product user test:**
```
- 5 Egyptian users submit 3 topics each
- Q: "Does the reaction feel like Egypt you know?"
- Q: "Would you share this result?"
- Q: "What's missing?"
- Pass: >3/5 users would share at least one result
```

---

## Regression Suite (runs after every significant code change)

```
tests/v2/
  test_m1_demographic_distributions.py   # IPF calibration checks
  test_m1_cultural_atlas.py              # Atlas distributions vs. known data
  test_m2_persona_diversity.py           # Homogenization check
  test_m2_persona_quality.py             # Schema completeness, Egypt-specificity
  test_m3_world_feed_coverage.py         # Event coverage completeness
  test_m4_timeline_coherence.py          # Emotional trajectory plausibility
  test_m5_reaction_grounding.py          # RAG retrieval traceability
  test_m6_national_calibration.py        # Arab Barometer ground truth match
```

National calibration tests run **weekly** against fresh benchmark data — drift detection.

---

## Current Status (updated 2026-04-15)

| Milestone | Status | Next action |
|---|---|---|
| M1 — Data Foundation | 🔧 Partial | IPF ✅, districts ✅, 105 personas ✅; Cultural Atlas pending (LLM approach); scale to 10K pending ($3.6K) |
| M1d — Cultural Atlas | ⬜ Pending | LLM-generated approach (Opus), ~1 week, ~$20. No API access blockers. |
| M2 — Deep Persona Files | ✅ 105 done | 105 personas live with 12 sections each, name consistency, district-affluence mapping. Scale to 10K pending. |
| M2.5 — RDR | ⬜ Pending | Start after Arab Barometer data systematically parsed |
| M3 — World Feed + Env Metrics | ✅ Done | Weather, commodities, calendar, event classifier, hot topics, daily digest all live |
| M3.5 — Visual Interpreter | ⬜ Pending | Image analysis exists for feed posts; video interpreter not started |
| M4 — Daily Timeline | ✅ Done | DayRecord, emotional state, personal events, memory system, cron job, wired into voice pipeline |
| M5 — RAG Reactions | ⬜ Pending | Blocked on M2.5 (RDR). M4 dependency resolved. Need ChromaDB/pgvector. |
| M6 — Product Layer | ⬜ Pending | Blocked on M5 |
| Extra — Feed + Polls | ✅ Done | Posts, reactions, comments, DMs, polls with market context, persona voting |
| Extra — Survey System | ✅ Done | Formal surveys with deep personas, validated against real-world data |
| Extra — Chat Memory | ⬜ Pending | Persist DM chat history per user (1-2 days) |
