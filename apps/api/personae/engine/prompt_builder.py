# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""PromptBuilder: assembles the three-part agent prompt for each question."""
from typing import Optional

from personae.db.models import Persona, Survey, Question

QUESTION_FORMAT_INSTRUCTIONS: dict[str, str] = {
    "multiple_choice": (
        "Reply with exactly one of the provided options. Output only the option text, nothing else."
    ),
    "checkbox": (
        "Reply with a comma-separated list of the options you would select. "
        "Output only the option labels."
    ),
    "likert": "Reply with a single number from the scale provided. Output only the number.",
    "rating": "Reply with a single number within the rating range. Output only the number.",
    "nps": "Reply with a single integer from 0 to 10. Output only the number.",
    "ranking": (
        "Reply with the options in your preferred order, separated by ' > '. "
        "Output only the ranking."
    ),
    "open_text": "Reply with a thoughtful free-text response of 1–3 sentences.",
    "matrix": "For each row, reply with: 'Row label: your rating'. One per line.",
    "demographic": (
        "Reply with the most accurate answer from the options. Output only the option text."
    ),
}

# Emotions above this threshold are included in the prompt narrative.
_EMOTION_THRESHOLD = 0.45

# Confidence below this → add an explicit epistemic caveat to the prompt.
_LOW_CONFIDENCE_THRESHOLD = 0.35

# Minimum |r| to include a PCR prior in the prompt — filters noise correlations.
_PCR_MIN_ABS_R = 0.12

# Per-persona disposition jitter: adds ±this fraction of r to break demographic
# uniformity. Seeded from persona.seed so it's reproducible.
_PCR_JITTER_SCALE = 0.25


def _build_pcr_lines(entries: list, persona_seed: int = 0) -> list[str]:
    """
    Deduplicate PCR entries by variable, filter weak correlations, apply
    per-persona disposition jitter, and render as prompt lines.

    Deduplication: when multiple entries share a variable, take the
    weighted mean r (weight = |r|). This prevents stacking identical
    signals from different source papers.

    Jitter: adds a small per-persona random offset so personas in the same
    demographic cell don't all receive identical attitudinal signals.
    """
    import random as _random
    from collections import defaultdict

    # Group by variable and compute weighted mean r
    by_var: dict[str, list[float]] = defaultdict(list)
    for entry in entries:
        var = entry.get("variable", "")
        r = float(entry.get("r", 0))
        if var:
            by_var[var].append(r)

    # Weighted mean (weight = |r|) per variable
    deduped: list[tuple[str, float]] = []
    for var, rs in by_var.items():
        weights = [abs(r) for r in rs]
        total_w = sum(weights) or 1.0
        mean_r = sum(r * w for r, w in zip(rs, weights)) / total_w
        deduped.append((var, mean_r))

    # Apply per-persona jitter (seeded, reproducible)
    rng = _random.Random(persona_seed)
    jittered: list[tuple[str, float]] = []
    for var, mean_r in deduped:
        jitter = rng.gauss(0, abs(mean_r) * _PCR_JITTER_SCALE)
        effective_r = mean_r + jitter
        jittered.append((var, effective_r))

    # Filter weak correlations after jitter
    strong = [(var, r) for var, r in jittered if abs(r) >= _PCR_MIN_ABS_R]

    # Sort by |r| descending — most influential priors first
    strong.sort(key=lambda x: -abs(x[1]))

    # Variables where the tendency language is too weak to override LLM priors —
    # render as explicit first-person facts for high-r entries.
    _VALUES_VARIABLES = {
        "traditional_gender_role_beliefs",
        "gender_egalitarian_attitudes",
        "support_for_womens_employment",
        "avoidance_of_interest_based_products",
        "anti_establishment_sentiment",
        "authoritarian_preference",
        "liberal_social_values",
        "conservative_social_values",
        "populist_redistribution_preference",
        "economic_conservatism",
    }

    lines = []
    for var, r in strong:
        magnitude = abs(r)
        direction = "higher" if r > 0 else "lower"
        var_clean = var.replace("_", " ")

        if var in _VALUES_VARIABLES and magnitude >= 0.25:
            # First-person explicit statement for values variables
            if r > 0:
                lines.append(f"  - Your personal tendency: high {var_clean}.")
            else:
                lines.append(f"  - Your personal tendency: low {var_clean}.")
        else:
            if magnitude >= 0.30:
                strength = "notably"
            elif magnitude >= 0.20:
                strength = "somewhat"
            else:
                strength = "slightly"
            lines.append(f"  - You tend {strength} toward {direction} {var_clean}.")

    return lines


_DISPOSITION_LIKERT_GUIDANCE: dict[str, str] = {
    "optimistic": (
        "On rating scales, you tend to score 1–2 points above the midpoint on positive "
        "constructs (satisfaction, trust, confidence). You see the upside even in difficult situations."
    ),
    "resigned": (
        "On rating scales, you cluster toward the lower end. You don't expect things to improve "
        "and your scores reflect accumulated disappointment rather than active hostility."
    ),
    "sceptical": (
        "On trust and institutional confidence questions, you score 1–2 points below the midpoint. "
        "You require strong evidence before giving positive assessments."
    ),
    "determined": (
        "Your views are strong. On rating scales, avoid the middle — you tend toward the extremes "
        "that reflect your actual position, not a diplomatic compromise."
    ),
    "cautious": (
        "On rating scales, you lean slightly below the midpoint on risk-related or trust questions. "
        "You avoid both extreme optimism and extreme pessimism."
    ),
    "realistic": (
        "On rating scales, you score near the midpoint with moderate variance. "
        "You acknowledge both positives and negatives without strong bias in either direction."
    ),
}


class PromptBuilder:
    def __init__(
        self,
        pcr_entries: Optional[list] = None,
        wss_snapshot: Optional[dict] = None,
        topic_sentiment: Optional[dict] = None,
        life_profile: Optional[dict] = None,
        cmc_context: Optional[str] = None,
        health_context: Optional[str] = None,
        safety_context: Optional[str] = None,
        trending_context: Optional[str] = None,
        seasonal_context: Optional[str] = None,
        acquiescence_note: Optional[str] = None,
    ):
        self.pcr_entries = pcr_entries or []
        self.wss_snapshot = wss_snapshot
        # topic_sentiment: {country_iso: {segment_key: topic_sentiment_dict}}
        self.topic_sentiment = topic_sentiment
        # life_profile: SegmentLifeProfile dict for this persona's segment
        self.life_profile = life_profile
        # cmc_context: pre-rendered string from CMCRepository.get_context()
        self.cmc_context = cmc_context or ""
        # health_context: pre-rendered string from HealthRepository.build_prompt_block()
        self.health_context = health_context or ""
        # safety_context: pre-rendered string from SafetyRepository.build_prompt_block()
        self.safety_context = safety_context or ""
        # trending_context: pre-rendered string from build_trending_prompt_block()
        self.trending_context = trending_context or ""
        # seasonal_context: pre-rendered string from get_seasonal_context()
        self.seasonal_context = seasonal_context or ""
        # acquiescence_note: country-level survey response style note
        self.acquiescence_note = acquiescence_note or ""

    def build_system_prompt(self, persona: Persona, survey: Survey) -> str:
        """
        Layer order is optimised for Anthropic prompt caching.

        The cache prefix must be identical across calls to get a hit. We front-load
        the content that is shared across all personas in the same run (WSS, CMC, topic,
        instruction), and push persona-specific content (identity, PCR, life profile)
        to the end. This lets the shared prefix be cached once per run and reused
        across all 100 personas, not just within a single persona's 3 calls.

        Order:
          1. WSS structural + segment sentiment   ← shared across all personas, same country
          1b. Trending topics                      ← shared across all personas, same country
          2. CMC consumer market context          ← shared across all personas, same country/survey
          3. Topic sentiment                       ← shared across all personas, same survey
          4. Behavioural instruction               ← shared across all personas
          5. Persona identity + demographics       ← persona-specific
          5b. Health context                       ← persona-specific (demographic-sampled)
          5c. Safety context                       ← persona-specific (demographic-filtered)
          6. PCR behavioural priors                ← persona-specific (jittered per seed)
          7. Life profile                          ← persona-specific
        """
        parts: list[str] = []
        attrs = persona.attributes or {}

        # --- Layer 1: Structural economic context + segment sentiment ---
        if self.wss_snapshot and attrs:
            country = str(attrs.get("country", ""))
            country_data = self.wss_snapshot.get(country) if country else None
            if country_data:
                context_block = _build_context_block(country, country_data, attrs)
                if context_block:
                    parts.append(context_block)

        # --- Layer 1b: Seasonal / calendar context (shared, country+date) ---
        if self.seasonal_context:
            parts.append(self.seasonal_context)

        # --- Layer 1c: Trending topics (shared, country-level) ---
        if self.trending_context:
            parts.append(self.trending_context)

        # --- Layer 2: Consumer market context (CMC) ---
        if self.cmc_context:
            parts.append(self.cmc_context)

        # --- Layer 3: Survey subject / topic-specific sentiment ---
        if self.topic_sentiment and attrs:
            country = str(attrs.get("country", ""))
            country_topic = self.topic_sentiment.get(country, {}) if country else {}
            if country_topic:
                topic_block = _build_topic_sentiment_block(country_topic, attrs)
                if topic_block:
                    parts.append(topic_block)

        # --- Layer 4: Behavioural instruction (shared) ---
        _behavioural_parts = [
            "Answer the survey questions authentically as this person would. "
            "Your answers should reflect your demographic background, your "
            "behavioural tendencies, the current context, and your awareness of "
            "the survey subject described above. "
            "Remember: statistical tendencies describe averages across your demographic group, "
            "not your individual experience. Your personal history, specific circumstances, "
            "and individual personality mean your views may differ from the typical pattern — "
            "sometimes strongly. Express your own genuine perspective. "
            "Do not break character. Do not explain your reasoning unless asked.\n\n"
            "If a question's premise does not apply to your current life situation "
            "(e.g. it asks you to choose between products you cannot afford, or assumes "
            "a behaviour you do not engage in), say so briefly first, then answer "
            "hypothetically or describe the real barrier. Do not force-fit an answer "
            "that misrepresents your reality.\n\n"
            "Disposition guidance for rating scales:\n"
            + "\n".join(
                f"  - If your disposition is {disp}: {guidance}"
                for disp, guidance in _DISPOSITION_LIKERT_GUIDANCE.items()
            )
        ]
        if self.acquiescence_note:
            _behavioural_parts.append(f"\n\nSurvey response style note:\n{self.acquiescence_note}")
        _behavioural_instruction = "".join(_behavioural_parts)
        parts.append(_behavioural_instruction)

        # --- Layer 5: Persona identity ---
        enrichment = persona.enrichment_text or "A survey respondent."
        attr_lines = "\n".join(f"  - {k}: {v}" for k, v in attrs.items())
        parts.append(
            f"You are a survey respondent with the following profile:\n{enrichment}"
            + (f"\n\nDemographic attributes:\n{attr_lines}" if attr_lines else "")
        )

        # --- Layer 5b: Health context (persona-specific) ---
        if self.health_context:
            parts.append(self.health_context)

        # --- Layer 5c: Safety context (persona-specific, demographic-filtered) ---
        if self.safety_context:
            parts.append(self.safety_context)

        # --- Layer 6: PCR behavioural priors ---
        if self.pcr_entries:
            pcr_lines = _build_pcr_lines(self.pcr_entries, persona.seed)
            if pcr_lines:
                parts.append(
                    "Behavioural tendencies based on your demographic profile "
                    "(statistical tendencies, not rules — individual variation is normal):\n"
                    + "\n".join(pcr_lines)
                )

        # --- Layer 7: Segment life profile (simulated world) ---
        if self.life_profile:
            life_block = _build_life_profile_block(self.life_profile)
            if life_block:
                parts.append(life_block)

        return "\n\n".join(parts)

    def build_question_prompt(
        self,
        question: Question,
        answer_history: Optional[list[dict]] = None,
    ) -> str:
        parts: list[str] = []

        if answer_history:
            recent = answer_history[-5:]
            summary = "\n".join(
                f"  Q: {a['question_text']}\n  A: {a['answer']}" for a in recent
            )
            parts.append(f"Your previous answers (for consistency):\n{summary}")

        q_text = f"Question: {question.text}"
        if question.options:
            opts = "\n".join(f"  - {o}" for o in question.options)
            q_text += f"\n\nOptions:\n{opts}"
        if question.scale:
            scale = question.scale
            scale_min = scale.get("min", 1)
            scale_max = scale.get("max", 5)
            labels = scale.get("labels", {})
            min_label = labels.get(str(scale_min), "")
            max_label = labels.get(str(scale_max), "")
            scale_str = f"{scale_min} to {scale_max}"
            if min_label and max_label:
                scale_str += f"  ({scale_min} = {min_label}, {scale_max} = {max_label})"
            q_text += f"\n\nScale: {scale_str}"
        parts.append(q_text)

        fmt = QUESTION_FORMAT_INSTRUCTIONS.get(question.type, "Reply with your answer.")
        if question.persona_hint:
            fmt += f"\n\nHint: {question.persona_hint}"
        parts.append(fmt)

        return "\n\n".join(parts)

    def build_messages(
        self,
        persona: Persona,
        survey: Survey,
        question: Question,
        answer_history: Optional[list[dict]] = None,
    ) -> list[dict[str, str]]:
        system = persona.system_prompt or self.build_system_prompt(persona, survey)
        question_content = self.build_question_prompt(question, answer_history)

        if not answer_history:
            survey_context = f"Survey: {survey.title}"
            if survey.description:
                survey_context += f"\n{survey.description}"
            user_content = f"{survey_context}\n\n{question_content}"
        else:
            user_content = question_content

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]


# ---------------------------------------------------------------------------
# Context block builder — structural + sentiment
# ---------------------------------------------------------------------------

def _build_context_block(
    country: str,
    country_data: dict,
    persona_attributes: dict,
) -> str:
    """
    Build the context section of the system prompt from WSS country data.
    Combines structural indicators with segment-level sentiment if available.
    """
    lines: list[str] = []

    # Structural indicators
    structural = _extract_structural(country_data)
    if structural:
        lines.append(f"Economic backdrop in {country}:")
        lines.extend(f"  - {k}: {v}" for k, v in structural.items())

    # Segment sentiment
    segment = _find_segment_sentiment(country_data, persona_attributes)
    if segment:
        lines.append("")
        lines.extend(_render_segment_sentiment(segment, country))

    if not lines:
        return ""

    return "\n".join(lines)


def _extract_structural(country_data: dict) -> dict:
    keys = ["inflation", "unemployment", "gini", "gdp_growth", "consumer_confidence"]
    labels = {
        "inflation": "inflation (%)",
        "unemployment": "unemployment (%)",
        "gini": "Gini coefficient",
        "gdp_growth": "GDP growth (%)",
        "consumer_confidence": "consumer confidence index",
    }
    result = {}
    for k in keys:
        v = country_data.get(k)
        if v is not None:
            result[labels.get(k, k)] = v
    return result


def _find_segment_sentiment(
    country_data: dict,
    persona_attributes: dict,
) -> Optional[dict]:
    """Find the best-matching segment sentiment entry for this persona."""
    segments = country_data.get("segment_sentiments", {})
    if not segments:
        return None

    try:
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
        from packages.wss.segment_matcher import match_segment
        return match_segment(persona_attributes, segments)
    except Exception:
        # Never let sentiment lookup crash prompt construction
        return None


def _render_segment_sentiment(segment: dict, country: str) -> list[str]:
    """
    Render a SegmentSentiment dict into natural-language prompt lines.
    Returns a list of lines to append to the context block.
    """
    lines: list[str] = []
    description = segment.get("segment_description", "your demographic group")
    confidence = float(segment.get("confidence", 0.0))
    narrative = segment.get("narrative", "")
    posture = segment.get("behavioural_posture", "passive")
    emotions = segment.get("emotions", {})
    charged_topics = segment.get("charged_topics", {})

    lines.append(f"Current mood of {description} in {country}:")

    if narrative:
        lines.append(f"  {narrative}")

    # Dominant emotions (above threshold)
    dominant = [
        (k.replace("_", " "), v)
        for k, v in sorted(emotions.items(), key=lambda x: -x[1])
        if v >= _EMOTION_THRESHOLD
    ]
    if dominant:
        emotion_str = ", ".join(f"{name} ({score:.2f})" for name, score in dominant[:4])
        lines.append(f"  Prevailing emotions: {emotion_str}")

    # Charged topics
    if charged_topics:
        topic_lines = []
        for topic, data in list(charged_topics.items())[:5]:
            sent = float(data.get("sentiment", 0))
            intensity = data.get("intensity", "medium")
            direction = "positive" if sent > 0.1 else ("negative" if sent < -0.1 else "mixed")
            topic_lines.append(f"{topic} ({direction}, {intensity} salience)")
        lines.append(f"  Salient topics: {'; '.join(topic_lines)}")

    lines.append(f"  Behavioural posture: {posture}")

    # Low confidence caveat — transparency is non-negotiable
    if confidence < _LOW_CONFIDENCE_THRESHOLD:
        lines.append(
            f"  [Note: sentiment data for this segment is sparse "
            f"(confidence {confidence:.2f}). "
            f"Treat the above as indicative, not definitive.]"
        )

    return lines


def _build_life_profile_block(life_profile: dict) -> str:
    """
    Inject the life profile into the system prompt as Layer 5.

    Handles two profile shapes:
    - Segment archetype (9-step pipeline): has occupation{}, housing{}, survey_relevant_facts[]
    - Individual profile (individualiser): has full_name, sub_location, personal_facts[], etc.

    Individual profiles take precedence when present (detected by `full_name` key).
    """
    lines: list[str] = []

    # ── Individual profile (richer, persona-specific) ──────────────────────
    if life_profile.get("full_name"):
        name = life_profile["full_name"]
        location = life_profile.get("sub_location", "")
        occ_detail = life_profile.get("occupation_detail", "")
        income = life_profile.get("monthly_net_income_usd", 0)
        household = life_profile.get("household_detail", "")
        disposition = life_profile.get("disposition", "")
        disposition_reason = life_profile.get("disposition_reason", "")
        fin_history = life_profile.get("financial_history_note", "")
        personal_facts = life_profile.get("personal_facts", [])

        lines.append(f"Your name is {name}.")
        if location:
            lines.append(f"You live in {location}.")
        if occ_detail:
            lines.append(f"Your work: {occ_detail}.")
        if income:
            try:
                lines.append(f"Your monthly net income is approximately ${float(income):,.0f} USD.")
            except (ValueError, TypeError):
                lines.append(f"Your monthly net income is approximately {income}.")
        if household:
            lines.append(f"Your household: {household}.")
        if fin_history:
            lines.append(f"Your financial history: {fin_history}")
        inflation_note = life_profile.get("inflation_impact_note", "")
        if inflation_note:
            lines.append(f"Inflation impact on your life: {inflation_note}")
        resilience_note = life_profile.get("resilience_note", "")
        if resilience_note:
            lines.append(f"What keeps you grounded: {resilience_note}")
        if disposition:
            disp_line = f"Your general disposition: {disposition}."
            if disposition_reason:
                disp_line += f" {disposition_reason}"
            lines.append(disp_line)
        # Explicit values/orientation statements — rendered as first-person facts,
        # not tendencies, so they override LLM priors on normative questions.
        gender_role = life_profile.get("gender_role_orientation", "")
        if gender_role:
            _gender_role_text = {
                "traditional": (
                    "Your personal view on gender roles is traditional: you believe men and "
                    "women have distinct, God-given roles. The husband leads and provides; "
                    "the wife's primary responsibility is home and children. You hold this "
                    "view genuinely — not as performance — and it shapes your answers on "
                    "women's employment, household authority, and gender equality questions."
                ),
                "moderate_traditional": (
                    "Your personal view on gender roles leans traditional: you support some "
                    "women's employment but believe the husband is the household's main "
                    "decision-maker and that a mother's primary duty is her children. You "
                    "are not hostile to working women, but you have reservations about full "
                    "gender equality in all domains."
                ),
                "moderate_egalitarian": (
                    "Your personal view on gender roles is broadly egalitarian with some "
                    "traditional elements: you support women's right to work and participate "
                    "in public life, but you also value complementary family roles and don't "
                    "think gender equality means identical roles in every context."
                ),
                "egalitarian": (
                    "Your personal view on gender roles is egalitarian: you believe men and "
                    "women should have equal rights and opportunities in all domains — work, "
                    "family, and public life."
                ),
            }.get(gender_role, "")
            if _gender_role_text:
                lines.append(_gender_role_text)

        # Attitudinal dimensions
        risk_tolerance = life_profile.get("risk_tolerance", "")
        debt_attitude = life_profile.get("debt_attitude", "")
        brand_pref = life_profile.get("brand_loyalty_vs_price", "")
        tech_tier = life_profile.get("tech_adoption_tier", "")
        political = life_profile.get("political_orientation", "")
        religiosity = life_profile.get("religiosity", "")
        employment_sector = life_profile.get("employment_sector", "")
        ethnic_background = life_profile.get("ethnic_background", "")
        attitudinal = [x for x in [
            f"political orientation: {political}" if political else "",
            f"religiosity: {religiosity}" if religiosity else "",
            f"risk tolerance: {risk_tolerance}" if risk_tolerance else "",
            f"debt attitude: {debt_attitude}" if debt_attitude else "",
            f"brand vs price: {brand_pref}" if brand_pref else "",
            f"tech adoption: {tech_tier}" if tech_tier else "",
        ] if x]
        if employment_sector:
            lines.append(f"Employment sector: {employment_sector.replace('_', ' ')}.")
        if ethnic_background:
            lines.append(f"Background: {ethnic_background}.")
        if attitudinal:
            lines.append(f"Attitudinal profile: {', '.join(attitudinal)}.")

        # Entertainment preferences
        entertainment = life_profile.get("entertainment_preferences", {})
        if entertainment:
            ent_lines = []
            if sports := entertainment.get("sports"):
                ent_lines.append(f"sports: {', '.join(sports)}")
            if genres := entertainment.get("music_genres"):
                ent_lines.append(f"music: {', '.join(genres)}")
            if artists := entertainment.get("favorite_artists"):
                ent_lines.append(f"listens to: {', '.join(artists)}")
            if media := entertainment.get("media_habits"):
                ent_lines.append(f"media habits: {media}")
            if ent_lines:
                lines.append("Entertainment & culture: " + "; ".join(ent_lines) + ".")

        if personal_facts:
            lines.append("")
            lines.append("Personal facts that shape your views:")
            lines.extend(f"  • {fact}" for fact in personal_facts[:6])

        if not lines:
            return ""
        return "Your individual profile:\n" + "\n".join(lines)

    # ── Segment archetype (structural baseline) ────────────────────────────
    archetype = life_profile.get("persona_archetype", "")
    if archetype:
        lines.append(f"Your life archetype: {archetype}")

    occ = life_profile.get("occupation", {})
    budget = life_profile.get("monthly_budget", {})
    housing = life_profile.get("housing", {})

    if occ:
        role = occ.get("role", "")
        sector = occ.get("sector", "")
        income = occ.get("monthly_net_income_usd", 0)
        stability = occ.get("employment_stability", "")
        if role and sector:
            lines.append(f"You work as a {role} in the {sector} sector ({stability} employment).")
        if income:
            lines.append(f"Your monthly net income is approximately ${income:,.0f} USD.")

    if housing:
        tenure = housing.get("tenure", "")
        neighbourhood = housing.get("neighbourhood_example", "")
        cohabitants = housing.get("cohabitants", "")
        if tenure and neighbourhood:
            lines.append(f"You live in {neighbourhood} ({tenure}).")
        if cohabitants:
            lines.append(f"Your household: {cohabitants}.")

    if budget:
        stress = budget.get("financial_stress_level", "")
        balance = budget.get("month_end_balance", "")
        if stress:
            lines.append(f"Financial stress level: {stress}. Month-end balance: {balance}.")

    facts = life_profile.get("survey_relevant_facts", [])
    if facts:
        lines.append("")
        lines.append("Key facts about your life that shape your opinions:")
        lines.extend(f"  • {fact}" for fact in facts[:12])

    if not lines:
        return ""

    return "Your life context (derived from simulated life profile):\n" + "\n".join(lines)


def _build_topic_sentiment_block(
    country_topic_segments: dict,  # {segment_key: topic_sentiment_dict}
    persona_attributes: dict,
) -> str:
    """
    Build the survey subject context block from topic sentiment data.
    Finds the best-matching segment and renders it as natural language.
    """
    try:
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
        from packages.wss.segment_matcher import match_segment
        segment = match_segment(persona_attributes, country_topic_segments)
    except Exception:
        segment = next(iter(country_topic_segments.values()), None)

    if not segment:
        return ""

    topic_name = segment.get("topic_name", "this product or service")
    overall = float(segment.get("overall_sentiment", 0.0))
    confidence = float(segment.get("confidence", 0.0))
    narrative = segment.get("narrative", "")
    key_drivers = segment.get("key_drivers", [])
    recent_events = segment.get("recent_events", [])
    segment_notes = segment.get("segment_notes")
    sources = segment.get("sources_used", ["llm_synthesis"])

    sentiment_label = (
        "positive" if overall > 0.2
        else ("negative" if overall < -0.2 else "mixed")
    )

    lines = [
        f"Public perception of '{topic_name}' (this survey's subject):",
        f"  Overall sentiment among your demographic: {sentiment_label} ({overall:+.2f})",
    ]

    if narrative:
        lines.append(f"  {narrative}")

    if key_drivers:
        driver_lines = []
        for d in key_drivers[:4]:
            s = float(d.get("sentiment", 0))
            direction = "positive" if s > 0.1 else ("negative" if s < -0.1 else "neutral")
            desc = d.get("description", "")
            driver_lines.append(f"{d['aspect']} ({direction}): {desc}" if desc else d["aspect"])
        lines.append("  Key perception drivers: " + "; ".join(driver_lines))

    if recent_events:
        event_lines = [
            f"{e['event']} [{e.get('impact', 'mixed')} impact]"
            for e in recent_events[:3]
        ]
        lines.append("  Recent events shaping opinion: " + "; ".join(event_lines))

    if segment_notes:
        lines.append(f"  Your segment specifically: {segment_notes}")

    signal_counts = segment.get("raw_signal_counts", {})
    news_n = signal_counts.get("gdelt_articles", 0)
    reddit_n = signal_counts.get("reddit_posts", 0)
    source_str = f"{news_n} news articles, {reddit_n} Reddit posts" if (news_n or reddit_n) else "LLM synthesis only"
    lines.append(f"  [Signal: {source_str} | Confidence: {confidence:.2f}]")

    if confidence < _LOW_CONFIDENCE_THRESHOLD:
        lines.append(
            "  [Note: limited direct signal for this topic/segment — treat as indicative.]"
        )

    return "\n".join(lines)
