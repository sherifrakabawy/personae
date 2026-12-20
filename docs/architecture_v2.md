# Personae Architecture v2 — Deep Persona Model

**Last updated:** 2026-04-05

---

## Conceptual Shift from v1

```
V1 MODEL                           V2 MODEL
────────────────────────────────────────────────────────────────
Demographics + traits              Deep knowledge base per persona
LLM improvises at inference        LLM retrieves then reacts
Static profile                     Living history that accumulates daily
Census-sampled (rough)             IPF-calibrated to real distributions
Guessed cultural traits            Data-derived from social media analysis
Reacts to content in isolation     Reacts through accumulated experience
~10 fields per persona             ~50–500 KB per persona + daily records
Economic hardship dominates        Hundreds of competing trait frameworks
```

The core problem with v1: the LLM fills gaps at inference time, and since the dominant signal in Egyptian training data is economic stress, that bleeds into every reaction. A real person has thousands of *specific* facts that constrain and color their reactions — most unrelated to economics.

The fix: each persona becomes a **retrieval corpus**, not a prompt. Reactions are generated only through retrieved personal context.

---

## Full System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         DATA LAYER                               │
│                                                                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  CENSUS DATA    │  │  SURVEY DATA    │  │ SOCIAL MEDIA    │  │
│  │                 │  │                 │  │   CORPUS        │  │
│  │ CAPMAS census   │  │ Arab Barometer  │  │                 │  │
│  │ Population      │  │ World Values    │  │ Facebook pages  │  │
│  │ Geographic      │  │ Afrobarometer   │  │   & groups      │  │
│  │ Education       │  │ Pew Research    │  │ X trending +    │  │
│  │ Occupation      │  │ CAPMAS surveys  │  │   geo-tagged    │  │
│  └────────┬────────┘  └────────┬────────┘  │ YouTube trending│  │
│           └────────────┬───────┘           │ TikTok trending │  │
│                        │                   │ News comments   │  │
│                        │                   └────────┬────────┘  │
│                        │                            │           │
│                        ▼                            │           │
│  ┌─────────────────────────────────────────────┐    │           │
│  │   RDR — RESPONSE DISTRIBUTION REPOSITORY   │    │           │
│  │                                             │    │           │
│  │ Question-level empirical distributions:     │    │           │
│  │   YouGov Egypt, Ipsos MENA, Arab Barometer  │    │           │
│  │   Pew Research, HIECS consumption survey    │    │           │
│  │                                             │    │           │
│  │ Schema: question_topic × demographic_bucket │    │           │
│  │   → historical answer distribution          │    │           │
│  │   → confidence score + data vintage         │    │           │
│  │                                             │    │           │
│  │ Used at reaction time as a soft prior:      │    │           │
│  │   "78% of lower-middle Delta women aged     │    │           │
│  │    35-54 express high concern about food    │    │           │
│  │    prices [Arab Barometer 2022]"            │    │           │
│  └──────────────────┬──────────────────────────┘    │           │
│                     └──────────────┬────────────────┘           │
│                                    ▼                            │
│  ┌─────────────────────────────┐                    │           │
│  │    DISTRIBUTION ENGINE      │                    ▼           │
│  │                             │  ┌─────────────────────────┐  │
│  │ IPF calibration             │  │  CULTURAL ATLAS BUILDER  │  │
│  │ Joint distributions         │  │                         │  │
│  │ Known correlations          │  │ Engagement analysis     │  │
│  │   (Christian → urban, etc.) │  │ Co-engagement graph     │  │
│  │ Demographic vectors (10K)   │  │ Community detection     │  │
│  │ Population weights          │  │ Distribution extraction │  │
│  └─────────────┬───────────────┘  └────────────┬────────────┘  │
│                └──────────────────┬─────────────┘               │
│                                   ▼                             │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │                   CULTURAL ATLAS (JSON)                    │ │
│  │                                                            │ │
│  │  football_clubs, celebrities, music artists, media_diet,   │ │
│  │  religious_figures, political_leanings, regional_culture,  │ │
│  │  TV_shows, food_preferences, humor_styles                  │ │
│  │  — all as calibrated distributions with confidence scores  │ │
│  └────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                    COUNTRY CONTEXT LAYER                         │
│                                                                  │
│  Layer 1: STRUCTURAL BASELINE (quarterly)                        │
│    Inflation, unemployment, pound rate, infrastructure reality,  │
│    housing crisis, political climate, freedom of expression risk │
│    Sources: World Bank, IMF, CAPMAS                             │
│                                                                  │
│  Layer 2: CURRENT NATIONAL MOOD (daily)                          │
│    Aggregate sentiment from X + Facebook comments               │
│    Trust in institutions after recent events                     │
│    Collective trauma/joy signals                                 │
│                                                                  │
│  Layer 3: HYPERLOCAL CONTEXT (weekly, per governorate)           │
│    Regional Facebook groups sentiment                            │
│    Governorate-level news events                                 │
│    Local infrastructure / sectarian tension signals             │
│                                                                  │
│  → Shared ambient prior injected into every persona's daily      │
│    digest. Individual traits modulate impact, not direction.     │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                   PERSONA GENERATION LAYER                       │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                    PERSONA FACTORY                         │  │
│  │                                                            │  │
│  │  1. Sample demographic vector (IPF-calibrated)            │  │
│  │  2. Sample cultural traits (from Cultural Atlas)          │  │
│  │  3. Sample dispositional traits (survey priors)           │  │
│  │  4. Apply known correlations (Christian→urban, etc.)      │  │
│  │  5. Inject deliberate variance:                           │  │
│  │       - One contrarian opinion (minority distribution)    │  │
│  │       - One idiosyncratic taste                           │  │
│  │       - Personal wound / formative triumph                │  │
│  │       - ~5% outlier personas (rare-but-real archetypes)   │  │
│  │  6. Generate deep persona file (Claude Opus, one-time):   │  │
│  │       - Childhood & formative experiences                 │  │
│  │       - 15 named relationships with histories             │  │
│  │       - 500+ specific opinions (from survey distributions)│  │
│  │       - Detailed tastes: songs, films, food, places       │  │
│  │       - Emotional triggers and wounds                     │  │
│  │       - Dialect markers and speech patterns               │  │
│  │  7. Assign population weight (for aggregation)            │  │
│  │  8. Generate personal annual calendar                     │  │
│  └────────────────────────────────────────────────────────────┘  │
│                               │                                  │
│                               ▼                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │              PERSONA STORE (10,000 personas)               │  │
│  │                                                            │  │
│  │  persona_{id}/                                             │  │
│  │    profile.json          ← deep static file (~50-500KB)   │  │
│  │    calendar.json         ← annual schedule                │  │
│  │    media_diet.json       ← platforms, sources, diet       │  │
│  │    history/              ← daily records (append-only)    │  │
│  │      2026-04-04.json                                       │  │
│  │    emotional_trajectory.json  ← 30-day rolling state      │  │
│  │    memory_index/         ← vector embeddings              │  │
│  │      significant_events.index                             │  │
│  │      opinions_stated.index                                │  │
│  │      relationships.index                                  │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                    DAILY TIMELINE ENGINE                         │
│                                                                  │
│  ┌──────────────────────────┐   ┌──────────────────────────────┐ │
│  │   WORLD FEED (daily)     │   │   PERSONAL LIFE ENGINE       │ │
│  │                          │   │                              │ │
│  │ RSS: Al-Masry Al-Youm,   │   │ Personal calendar check      │ │
│  │   Youm7, BBC Arabic,     │   │ Stochastic event draw        │ │
│  │   Egypt Independent      │   │   (illness, argument, joy,   │ │
│  │ Facebook top posts       │   │    unexpected expense, etc.) │ │
│  │   (per segment cluster)  │   │ Seasonal rhythm modifiers    │ │
│  │ X (Twitter) feed:        │   │   (Ramadan, summer, exams)   │ │
│  │   trending topics,       │   │ Relationship events          │ │
│  │   key accounts tracker,  │   │ WhatsApp amplification model │ │
│  │   geo-tagged local posts │   │   (viral FB → family groups) │ │
│  │ YouTube Egypt trending   │   │                              │ │
│  │ TikTok Egypt trending    │   │                              │ │
│  │ Google Trends Egypt      │   │                              │ │
│  │ Governorate news feeds   │   │                              │ │
│  └─────────────┬────────────┘   └───────────────┬──────────────┘ │
│                │                                │               │
│  ┌─────────────▼────────────────────────────────▼─────────────┐  │
│  │           DAILY HOT TOPICS ENGINE                          │  │
│  │                                                            │  │
│  │  Cross-platform topic merger:                              │  │
│  │    X trending + Facebook top posts + YouTube trending +    │  │
│  │    news RSS → unified topic clusters                       │  │
│  │                                                            │  │
│  │  Three layers (all daily):                                 │  │
│  │    NATIONAL    top 20 topics by cross-platform reach       │  │
│  │    REGIONAL    top 10 per region (Cairo, Alex, Delta,      │  │
│  │                Canal, Upper Egypt, Sinai/frontier)          │  │
│  │    GOVERNORATE top 5 per governorate (local FB groups +    │  │
│  │                geo-tagged X + regional news outlets)        │  │
│  │                                                            │  │
│  │  Per topic:                                                │  │
│  │    category, emotional valence, affected demographics,     │  │
│  │    platform breakdown, lifecycle stage (emerging→peak→     │  │
│  │    declining→dead), lifespan estimate                      │  │
│  │                                                            │  │
│  │  Output: hot_topics/YYYY-MM-DD.json                        │  │
│  │  Consumed by Daily Digest Composer for per-persona feed    │  │
│  └─────────────────────────────────┬──────────────────────────┘  │
│                                │                                │
│  ┌─────────────────────────────▼──────────────────────────────┐  │
│  │           DAILY ENVIRONMENTAL METRICS (per governorate)    │  │
│  │                                                            │  │
│  │  WEATHER          Open-Meteo API (free, no key)            │  │
│  │    temperature, humidity, dust/khamsin, precipitation      │  │
│  │    → modifies: outdoor activity, mood baseline,            │  │
│  │      power consumption, agriculture concerns (rural)       │  │
│  │                                                            │  │
│  │  MARKET PRICES    Egyptian exchange / commodity scrapers   │  │
│  │    bread (baladi), tomatoes, onions, cooking oil, fuel     │  │
│  │    chicken, rice — daily market rate per governorate       │  │
│  │    USD/EGP exchange rate (daily)                           │  │
│  │    → modifies: economic anxiety, purchasing decisions      │  │
│  │                                                            │  │
│  │  INFRASTRUCTURE   Power cut schedule (per area)            │  │
│  │    planned outage schedule (EEHC scraper)                  │  │
│  │    traffic congestion index (Waze/Google Maps API)         │  │
│  │    → modifies: frustration level, commute stress          │  │
│  │                                                            │  │
│  │  SPORTS RESULTS   Egyptian football match results          │  │
│  │    CSL results, African competitions                       │  │
│  │    → modifies: mood of fans (club-specific)               │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                └────────────────┬────────────────┘               │
│                                 ▼                                │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │               DAILY DIGEST COMPOSER                        │  │
│  │                      (no LLM — pure arithmetic)            │  │
│  │                                                            │  │
│  │  Per persona:                                              │  │
│  │  1. Filter world events by relevance + media diet          │  │
│  │  2. Simulate social media feed (echo chamber filtering)    │  │
│  │  3. Simulate YouTube / TikTok consumption                  │  │
│  │  4. Model WhatsApp amplification for viral content         │  │
│  │  5. Merge personal stochastic events                       │  │
│  │  6. Apply seasonal rhythm modifiers                        │  │
│  │  7. Apply country context ambient prior                    │  │
│  │  8. Compute emotional state:                               │  │
│  │       weighted_sum(all_inputs) × persona_trait_modifiers   │  │
│  │  9. Write day record → history/YYYY-MM-DD.json             │  │
│  │  10. Update 30-day emotional trajectory                    │  │
│  │  11. Flag significant events → memory_index/               │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  Runs daily at 06:00 Cairo time via cron.                        │
│  10,000 personas × lightweight arithmetic ≈ seconds.            │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                      REACTION ENGINE                             │
│                                                                  │
│  Input: content to react to + persona selection                  │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │              VISUAL CONTENT INTERPRETER ("EYES")           │  │
│  │                                                            │  │
│  │  Runs before RAG when content includes image or video.     │  │
│  │                                                            │  │
│  │  IMAGE (Claude Vision / GPT-4o):                           │  │
│  │    → Extract: subject, setting, people, text overlays,     │  │
│  │      meme template, emotional tone, political symbols,     │  │
│  │      religious references, brand logos, humour type        │  │
│  │    → Produce: structured VisualContext object              │  │
│  │                                                            │  │
│  │  VIDEO (frame sampling + audio transcript):                │  │
│  │    → Sample N keyframes via ffmpeg                         │  │
│  │    → Transcribe audio (Whisper, Arabic)                    │  │
│  │    → Extract: speaker tone, dialect, content summary,      │  │
│  │      visual setting, emotional register                    │  │
│  │    → Produce: structured VideoContext object               │  │
│  │                                                            │  │
│  │  Output injected into RAG query alongside text content.    │  │
│  │  Persona reacts to BOTH what they read AND what they see.  │  │
│  │  Class-aware: upper-middle personas catch subtle irony;    │  │
│  │  lower-income personas react to explicit emotional cues.   │  │
│  └─────────────────────────────┬──────────────────────────────┘  │
│                                ▼                                 │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                    RAG RETRIEVAL                           │  │
│  │                                                            │  │
│  │  Semantic search across:                                   │  │
│  │    - Persona profile (deep static file)                    │  │
│  │    - Recent 7 days history (always included)               │  │
│  │    - Memory index (significant past events)                │  │
│  │    - Today's emotional state vector                        │  │
│  │    - Country context current mood                          │  │
│  │                                                            │  │
│  │  Output: top-k chunks most relevant to content             │  │
│  └─────────────────────────────┬──────────────────────────────┘  │
│                                ▼                                 │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │              LLM REACTION GENERATION                       │  │
│  │                                                            │  │
│  │  System: "You are {name}. React only through the context   │  │
│  │           provided. Do not invent traits not present."     │  │
│  │  Context: retrieved chunks                                 │  │
│  │  Input: content                                            │  │
│  │  Output: reaction grounded in specific personal history    │  │
│  └─────────────────────────────┬──────────────────────────────┘  │
│                                ▼                                 │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │               AGGREGATION ENGINE                           │  │
│  │                                                            │  │
│  │  Individual reactions × population weights                 │  │
│  │  → National distribution with confidence intervals         │  │
│  │  → Demographic segment breakdown                           │  │
│  │     (by age, gender, region, religion, class)              │  │
│  │  → Shareable result card                                   │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## The 10K → 100M Mapping

10,000 personas do not represent 10,000 unique individuals from 100M. They represent **dense sampling of the multi-dimensional trait space** of Egyptian society — similar to how a poll of 1,000 represents a nation through stratified sampling.

Each persona carries a **population weight** computed from the IPF calibration:

```
weight_i = (demographic_cell_population / total_population) / personas_in_cell
```

When aggregating reactions, `Σ(reaction_i × weight_i)` gives a population-representative estimate with known confidence intervals.

**Why 10K is approximately right**: Egypt's trait space has ~12–15 independent dimensions. At 3 values per dimension, that's 3^15 = ~14M combinations. Dense coverage of the meaningful subspace (where real Egyptians actually live) requires ~5K–15K personas. Below 5K you miss regional/subculture variation; above 15K you're mostly duplicating covered cells.

---

## Persona File Schema

Target: 20,000–100,000 tokens per persona, generated once, stored in vector DB.

```json
{
  "id": "...",
  "demographic_vector": { ... },
  "population_weight": 0.00012,

  "identity": {
    "full_name_ar": "...",
    "full_name_en": "...",
    "nickname": "...",
    "age": 34,
    "gender": "female",
    "governorate": "Assiut",
    "neighborhood": "...",
    "religion": "Muslim",
    "sect": "Sunni",
    "religiosity": "moderate"
  },

  "formative_history": {
    "childhood_summary": "...",
    "key_memories": ["...", "..."],
    "2011_revolution_experience": "...",
    "economic_trajectory": "declining",
    "education_experience": "..."
  },

  "relationships": [
    { "name": "...", "relation": "mother", "dynamic": "...", "current_status": "..." },
    ...
  ],

  "beliefs_and_values": {
    "religious_practice": "...",
    "private_deviations_from_stated_beliefs": "...",
    "political_history": "...",
    "gender_role_views": "...",
    "institutional_trust": { "army": 0.8, "police": 0.3, "media": 0.2 }
  },

  "opinions": {
    "bread_subsidies": "...",
    "sisi_government": "...",
    "israel_palestine": "...",
    "women_driving": "...",
    "... (500+ topics)": "..."
  },

  "tastes": {
    "football_club": "Ahly",
    "football_emotional_investment": 0.9,
    "favorite_musicians": ["Amr Diab", "Angham"],
    "favorite_films": ["...", "..."],
    "favorite_tv_shows": ["...", "..."],
    "food": { "favorite_dish": "...", "memories_attached": "..." },
    "places": { "favorite_cairo_area": "...", "dream_travel": "..." }
  },

  "media_diet": {
    "primary_platform": "facebook",
    "daily_usage_minutes": { "facebook": 180, "youtube": 60, "whatsapp": 90 },
    "news_sources_trusted": ["Youm7"],
    "news_sources_distrusted": ["state_tv"],
    "echo_chamber_score": 0.75,
    "misinformation_susceptibility": 0.6,
    "passive_vs_active_ratio": 0.3
  },

  "emotional_profile": {
    "baseline_affect": "mildly_anxious",
    "triggers": ["injustice", "son's education", "price increases"],
    "wounds": ["father's death 2019", "cancelled promotion 2023"],
    "resilience": 0.6,
    "locus_of_control": "external"
  },

  "speech_patterns": {
    "dialect": "Upper Egyptian Arabic",
    "register": "informal",
    "religious_expressions_frequency": "high",
    "humor_style": "dry, self-deprecating",
    "sample_posts": ["...", "...", "..."]
  }
}
```

---

## Annual Personal Calendar Schema

```json
{
  "religious": {
    "ramadan": { "fasting": true, "mood_modifier": "reflective_then_celebratory" },
    "eid_al_fitr": { "travel": "hometown", "family_gathering": true },
    "eid_al_adha": { "sacrifice": true },
    "friday_prayers": { "weekly": true }
  },
  "work": {
    "schedule": "sun-thu",
    "summer_holiday": { "start": "2026-06-15", "end": "2026-09-01" },
    "national_holidays": [ "..." ]
  },
  "family": {
    "school_year_start": "2026-09-21",
    "annual_trip_probability": 0.3,
    "wedding_season": "may-june"
  },
  "personal": {
    "birthday": "1992-11-03",
    "health_checkup_probability": 0.2
  }
}
```

---

## Stochastic Daily Event Probabilities

Conditioned on persona traits (illustrated values for Cairo urban persona):

```python
DAILY_EVENT_PROBS = {
    "argument_with_family":     0.04,
    "unexpected_expense":       0.02,
    "good_news_from_friend":    0.03,
    "traffic_worse_than_usual": 0.12,
    "power_cut":                0.03,
    "health_minor_complaint":   0.03,
    "social_gathering":         0.06,
    "watched_something_moving": 0.04,
    "religious_reflection":     0.05,
    "work_conflict":            0.03,
    "financial_stress_spike":   0.04,
}
```

---

## Seasonal Rhythm Modifiers

```python
ANNUAL_RHYTHMS = {
    "ramadan": {
        "sleep_pattern": "shifted_late",
        "social_activity": "very_high",
        "religiosity_expression": "elevated",
        "work_productivity": "lower",
        "tv_consumption": "very_high",
        "emotional_baseline": "reflective"
    },
    "school_exam_period": {
        "months": [5, 6],
        "affects": "personas_with_school_age_children",
        "stress_modifier": +0.3
    },
    "summer_north_coast": {
        "months": [7, 8],
        "affects": "upper_middle_class_urban",
        "social_media_down": True,
        "relaxation_modifier": +0.4
    },
    "football_season_peak": {
        "months": [9, 10, 11, 12, 1, 2, 3, 4, 5],
        "affects": "football_fans",
        "mood_tied_to_results": True
    }
}
```

---

## Technology Stack (additions to v1)

| Component | Technology |
|---|---|
| Persona file storage | JSON files + SQLite index |
| Vector embeddings | `sentence-transformers` (local, free) or OpenAI embeddings |
| Vector search | `chromadb` (local) or `pgvector` (postgres extension) |
| IPF engine | Custom Python (`ipfn` library or from scratch) |
| Social media scraping | Apify + CrowdTangle (Meta Content Library) + X API v2 |
| RSS aggregation | `feedparser` Python library |
| Daily cron | APScheduler (already in FastAPI) or system cron |
| Cultural Atlas | JSON file, versioned in git |
| Engagement analysis | `networkx` for co-engagement graph, `python-louvain` for community detection |
