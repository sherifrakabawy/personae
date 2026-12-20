# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Deep Persona File Generator — M2a.

Takes a demographic vector (from DistrictAnchoredSampler) + district profile
and calls Claude Opus to generate all 12 narrative sections.

Design principles:
  - Each section is generated in a SEPARATE call so:
      a) sections can be regenerated independently
      b) token limits are never hit
      c) each section can be embedded as its own chunk for RAG
  - The system prompt establishes the persona's demographic facts.
  - Each section prompt is tightly scoped with Egypt-specific grounding cues.
  - No section should mention "economic hardship" as a primary trait unless
    the persona's income truly puts them in extreme poverty — the prompt
    explicitly instructs diversity of motivation.
  - Language: Egyptian Arabic (عامية مصرية) for speech_patterns and
    daily_life sections; Modern Standard Arabic or English for others
    depending on education level.

Usage:
    from packages.deep_persona.district import DistrictRegistry
    from packages.deep_persona.ipf.district_sampler import DistrictAnchoredSampler
    from packages.deep_persona.persona.generator import PersonaGenerator

    registry = DistrictRegistry.load()
    sampler = DistrictAnchoredSampler(registry, seed=42)
    vectors = sampler.generate(n=10)

    gen = PersonaGenerator(model="claude-opus-4-6")
    personas = await gen.generate_batch(vectors, registry)
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

import anthropic

from .schema import DeepPersona, PersonaSection

log = logging.getLogger(__name__)

# Section generation order — identity first so later sections can reference the name
_SECTION_ORDER = [
    "identity",
    "biography",
    "relationships",
    "beliefs",
    "opinions",
    "tastes",
    "media_diet",
    "emotional_profile",
    "speech_patterns",
    "daily_life",
    "ambitions",
    "secrets",
]

# Sections that most directly feed the RAG reaction engine — use best model here
CRITICAL_SECTIONS = {"beliefs", "opinions", "emotional_profile", "speech_patterns"}

# Token targets per section (rough guide for the model)
_SECTION_TOKEN_TARGETS = {
    "identity":          200,
    "biography":         400,
    "relationships":     300,
    "beliefs":           350,
    "opinions":          500,
    "tastes":            300,
    "media_diet":        250,
    "emotional_profile": 300,
    "speech_patterns":   300,
    "daily_life":        350,
    "ambitions":         250,
    "secrets":           200,
}


class PersonaGenerator:
    """
    Generates DeepPersona files from demographic vectors.

    model:            Default Claude model (used for all sections unless overridden)
    section_models:   Per-section model overrides, e.g. {"beliefs": "claude-opus-4-6"}
                      Sections not in this dict use `model`.
    concurrency:      Max concurrent API calls (default: 5)
    sections:         Which sections to generate (default: all)

    Mixed-quality preset (use opus only for critical sections):
        PersonaGenerator.mixed(opus="claude-opus-4-6", sonnet="claude-sonnet-4-6")
    """

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        section_models: Optional[dict[str, str]] = None,
        concurrency: int = 5,
        sections: Optional[list[str]] = None,
    ):
        self.model = model
        self.section_models = section_models or {}
        self.concurrency = concurrency
        self.sections = sections or _SECTION_ORDER

    @classmethod
    def mixed(
        cls,
        opus: str = "claude-opus-4-6",
        sonnet: str = "claude-sonnet-4-6",
        **kwargs,
    ) -> "PersonaGenerator":
        """
        Use Opus for the 4 critical sections that feed the reaction engine,
        Sonnet for everything else.
        """
        section_models = {s: opus for s in CRITICAL_SECTIONS}
        return cls(model=sonnet, section_models=section_models, **kwargs)

    def model_for(self, section_name: str) -> str:
        return self.section_models.get(section_name, self.model)

    async def generate_one(
        self,
        vector: dict,
        registry=None,
        persona: Optional[DeepPersona] = None,
    ) -> DeepPersona:
        """
        Generate all sections for one persona vector.

        If persona is provided (stub), fills its sections in-place and returns it.
        Otherwise creates a new DeepPersona.
        """
        if persona is None:
            persona = DeepPersona.new(
                demographic_vector=vector,
                district_code=vector.get("district_code", "unknown"),
                cluster=vector.get("governorate_cluster", "unknown"),
            )

        district = None
        if registry:
            district = registry.get_by_code(persona.district_code)

        system_prompt = _build_system_prompt(persona, district)

        # Generate identity first so name is available for subsequent sections
        for section_name in self.sections:
            if getattr(persona, section_name) is not None:
                continue  # already generated — skip
            try:
                section = await self._generate_section(
                    section_name, persona, system_prompt,
                    model=self.model_for(section_name),
                )
                object.__setattr__(persona, section_name, section) if hasattr(persona, '__slots__') else setattr(persona, section_name, section)

                # Extract name from identity section
                if section_name == "identity" and not persona.name:
                    persona.name = _extract_name(section.text)

                log.debug("Generated %s for persona %s", section_name, persona.persona_id[:8])
            except Exception as exc:
                log.error("Failed to generate %s for %s: %s",
                          section_name, persona.persona_id[:8], exc)

        return persona

    async def generate_batch(
        self,
        vectors: list[dict],
        registry=None,
        progress_callback=None,
    ) -> list[DeepPersona]:
        """
        Generate DeepPersona files for a batch of vectors.

        Uses a semaphore to limit concurrency (avoid API rate limits).
        progress_callback: called with (completed, total) after each persona finishes.
        """
        sem = asyncio.Semaphore(self.concurrency)
        total = len(vectors)
        completed = 0
        results = [None] * total

        async def _one(i: int, vector: dict):
            nonlocal completed
            async with sem:
                p = await self.generate_one(vector, registry=registry)
                results[i] = p
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
                log.info("Persona %d/%d done: %s (%s)",
                         completed, total, p.name, p.persona_id[:8])

        await asyncio.gather(*[_one(i, v) for i, v in enumerate(vectors)])
        return [r for r in results if r is not None]

    async def _generate_section(
        self,
        section_name: str,
        persona: DeepPersona,
        system_prompt: str,
        model: Optional[str] = None,
    ) -> PersonaSection:
        """Call Claude to generate a single section."""
        client = anthropic.AsyncAnthropic()

        user_prompt = _build_section_prompt(section_name, persona)
        token_target = _SECTION_TOKEN_TARGETS.get(section_name, 300)
        effective_model = model or self.model

        response = await client.messages.create(
            model=effective_model,
            max_tokens=token_target * 2,  # generous ceiling
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        text = response.content[0].text.strip()
        tokens = response.usage.output_tokens
        keywords = _extract_keywords(section_name, text)

        return PersonaSection(
            text=text,
            keywords=keywords,
            model=self.model,
            tokens=tokens,
        )


# ── Prompt builders ───────────────────────────────────────────────────────────

def _build_lifestyle_context(v: dict) -> str:
    """Build lifestyle context block based on wealth tier and location."""
    wealth = v.get("wealth_tier", "")
    cluster = v.get("governorate_cluster", "")
    income = v.get("household_income_egp", 0)

    if wealth == "high" and income >= 45_000:
        compound_note = ""
        if cluster == "greater_cairo":
            compound_note = """This person very likely lives in a gated compound (كمبوند) in one of Cairo's new cities:
New Cairo (التجمع الخامس): Madinaty, Rehab City, Hyde Park, Mountain View, Palm Hills
6th of October / Sheikh Zayed: SODIC, Allegria, Palm Hills October, Dreamland, Beverly Hills
New Administrative Capital (العاصمة الإدارية): newer compounds for government/military-connected families
Pick a SPECIFIC compound that fits their income and social class."""
        elif cluster == "alexandria":
            compound_note = """May live in a compound on the North Coast (الساحل الشمالي) side or in newer
developments like San Stefano area, Smouha upscale buildings, or King Mariout gated communities."""
        else:
            compound_note = """May live in the nicest neighborhood of their city, possibly in a newer
gated development or a large private villa. Upper Egypt and Delta wealthy families often own
agricultural land and large homes rather than living in compounds."""

        return f"""This is a WEALTHY Egyptian ({income:,} EGP/month household income).
{compound_note}

Wealthy Egyptian lifestyle markers to consider:
- Private/international school for children (IG, American Diploma, or German system)
- Drives a recent model car (BMW, Mercedes, Hyundai Tucson, Toyota Fortuner — pick what fits)
- May have domestic help (شغالة), possibly live-in
- Shops at Carrefour City Centre, City Stars, Mall of Egypt, or equivalent
- Vacations: North Coast (الساحل) in summer, possibly Hurghada/Sharm, some travel abroad
- Social clubs: Gezira Club, Wadi Degla, Platinum Club, or equivalent
- May code-switch between Arabic and English naturally
- Instagram/TikTok user, likely follows Egyptian influencers
- Ramadan is still central but expressed differently (sohour at restaurants, expensive Ramadan tents)
- Class anxiety is real: they compare themselves UP (to the truly rich), not down"""

    elif wealth == "upper_middle" and income >= 22_000:
        return f"""This is an UPPER-MIDDLE CLASS Egyptian ({income:,} EGP/month household income).
They are comfortable but not wealthy — they may live in a nice apartment in an upscale neighborhood
(Zamalek, Maadi, Heliopolis, Mohandessin) or in a modest compound unit.
They aspire to compound life but may not afford the top-tier ones.
Private school for children (likely national curriculum private, not international).
Car: mid-range (Hyundai Elantra, Kia Sportage, Nissan Sunny — not luxury).
They are the class most squeezed by inflation — they feel they should be comfortable but aren't."""

    elif wealth == "very_low" and income < 2500:
        return f"""This person lives in genuine poverty ({income:,} EGP/month household income).
Daily survival is a real concern — food security, medicine, school supplies.
But do NOT make poverty their entire identity. They have humor, pride, relationships, and opinions."""

    return "No special lifestyle notes — standard middle/working class Egyptian life."


def _build_system_prompt(persona: DeepPersona, district=None) -> str:
    v = persona.demographic_vector

    # Build a compact district context block
    district_ctx = ""
    if district:
        district_ctx = f"""
District: {district.name_en} ({district.governorate_name_en})
District type: {district.unit_type}
Cluster: {district.cluster}
Population: {district.population_total.value:,} (2017 census)
District literacy: {district.literacy_rate_pct.value:.0%}
Schools in district: {district.n_public_primary_schools.value} public primary, {district.n_private_schools.value} private, {district.n_international_schools.value} international
Universities: {(district.n_public_universities.value or 0) + (district.n_private_universities.value or 0)} in district
Electricity: {district.avg_electricity_hours_per_day.value}h/day average
Internet penetration: {district.pct_households_internet.value:.0%}
Christian population: {district.pct_christian.value:.1%}
""".strip()
    else:
        district_ctx = f"District code: {persona.district_code}, Cluster: {persona.cluster}"

    # Map coded values to readable descriptions
    age_group = _age_label(v.get("age_group", ""))
    edu = _education_label(v.get("education", ""))
    employment = _employment_label(v.get("employment", ""))
    religion = _religion_label(v.get("religion", ""))
    wealth = _wealth_label(v.get("wealth_tier", ""))
    income = v.get("household_income_egp", 0)
    owns_car = v.get("owns_car", False)
    owns_home = v.get("owns_home", False)
    has_ac = v.get("has_ac", False)
    has_internet = v.get("has_internet", False)
    football_club = v.get("football_club", "")
    political = v.get("political_orientation", "")
    religiosity = v.get("religiosity", "")
    trust_army = v.get("trust_in_army", "")
    dialect = v.get("dialect_variant", "cairene")
    residence = v.get("residence", "urban")
    gender = v.get("gender", "")
    marital = v.get("marital_status", "")
    elec_hours = v.get("avg_electricity_hours_per_day", 20)

    return f"""You are writing a detailed, specific character profile for an Egyptian persona.
This persona is a real, complex individual — NOT a stereotype or archetype.
They have specific opinions, memories, contradictions, and a life story that is their own.

CRITICAL: Economic hardship should NOT be this person's defining characteristic unless they
are in extreme poverty (wealth tier: very_low with income < 2500 EGP/month). Egyptians have
rich inner lives — their defining traits come from family, religion, football, ambition,
humor, love, loss, neighborhood, and specific experiences. Economics is context, not identity.

═══ DEMOGRAPHIC FACTS (treat as ground truth) ═══
Gender: {gender}
Age group: {age_group}
Marital status: {marital}
Religion: {religion}
Religiosity: {religiosity}
Education: {edu}
Employment: {employment}
Wealth tier: {wealth}
Monthly household income: ~{income:,} EGP
Lives in: {residence} area

Assets owned: {'car' if owns_car else 'no car'}, {'owns home' if owns_home else 'rents'}, {'AC' if has_ac else 'no AC'}, {'internet access' if has_internet else 'no internet'}
Electricity: {elec_hours:.0f} hours/day average
Football: {football_club or 'not a football fan'}
Politics: {political}
Trust in army: {trust_army}
Dialect: {dialect}

═══ DISTRICT CONTEXT ═══
{district_ctx}

═══ LIFESTYLE CONTEXT ═══
{_build_lifestyle_context(v)}

═══ WRITING INSTRUCTIONS ═══
- Write in third person, present tense
- Be specific — use real Egyptian places, brands, TV shows, music, slang
- Names should be Egyptian and realistic for the religion/class (e.g. Mohamed, Sara, Mina, Nadia)
- Include specific contradictions — no one is perfectly consistent
- Reference real events from Egyptian life (2011 revolution, 2013, inflation years, COVID, football)
  only if they plausibly affected someone of this age/location/class
- Dialect in speech_patterns: use actual Egyptian Arabic (عامية مصرية)
- Do NOT mention that this is a synthetic or AI-generated persona
"""


def _build_section_prompt(section_name: str, persona: DeepPersona) -> str:
    name_hint = f" (their name is {persona.name})" if persona.name else ""
    token_target = _SECTION_TOKEN_TARGETS[section_name]

    prompts = {
        "identity": f"""Write the IDENTITY section for this persona{name_hint}.

Include:
- Full name (first + last, Egyptian, appropriate for religion and social class)
- Age (specific, from the age group)
- Physical description (height, build, how they dress day-to-day)
- Household composition (who lives with them)
- Home description (the actual apartment/house — size, neighborhood feel, what you see when you walk in)
- One distinctive physical habit or mannerism

Target: ~{token_target} words. Be specific and visual.""",

        "biography": f"""Write the BIOGRAPHY section for this persona{name_hint}.

Include:
- Where they were born and grew up
- 2-3 formative childhood memories (specific, sensory)
- Their school experience (which schools, what they were like as a student)
- One moment that changed the direction of their life
- How they got to their current job/situation
- One thing they are proud of, one they regret

Target: ~{token_target} words. Use specific years and Egyptian contexts.""",

        "relationships": f"""Write the RELATIONSHIPS section for this persona{name_hint}.

Include:
- Parents (alive/dead, relationship quality, how often they see them)
- Siblings (how many, dynamics)
- Romantic partner / spouse / or why they are single (specific, honest)
- 2-3 close friends (first names, where they know them from, what they do together)
- One person they have a complicated relationship with
- Their relationship with their neighbors

Target: ~{token_target} words. Name the people, make them specific.""",

        "beliefs": f"""Write the BELIEFS section for this persona{name_hint}.

Include:
- How they practice their religion in daily life (not just label — actual practice)
- What they genuinely believe about Egypt's political situation (be honest, not sanitized)
- Their view of the army and state — how they'd express it privately vs. publicly
- What they think about gender roles
- One belief they hold that would surprise people given their background
- One area where they are conflicted or uncertain

Target: ~{token_target} words. Avoid platitudes — these are private, honest views.""",

        "opinions": f"""Write the OPINIONS section for this persona{name_hint}.

Give their specific, opinionated take on AT LEAST the following topics:
1. Bread/fuel/electricity subsidies — what should happen
2. The 2011 revolution — how do they feel about it now
3. Israel/Gaza — their actual position (complex, not just "against")
4. Al-Ahly vs Zamalek — even if they don't follow football
5. Tiktok and social media — do they use it, what do they think
6. Whether to send children to private school or public school
7. Egyptian women who wear hijab vs. those who don't
8. Working abroad (emigrating) — tempting or betrayal?
9. Mahraganat music — love it, hate it, embarrassed by it?
10. One topic they feel strongly about that isn't in this list

Each opinion should be specific and show their personality. No hedging.
Target: ~{token_target} words.""",

        "tastes": f"""Write the TASTES section for this persona{name_hint}.

Include:
- Favorite foods and where they eat them (specific Egyptian dishes and places)
- Music: what they actually listen to day-to-day (specific artists, not just genres — Amr Diab, Tamer Hosny, Wegz, Cairokee, Sherine, Angham, mahrganat, etc.)
- Football: their relationship with the game (even if they don't watch)
- TV shows and movies — THIS IS CRITICAL, be very specific:
  * Egyptian movies they quote all the time (الكيت كات، إسماعيل ياسين، عسل أسود، الفيل الأزرق، ولاد رزق، صعيدي في الجامعة، إبراهيم الأبيض — pick what fits this persona's age and class)
  * Movie catchphrases they actually use in daily speech — e.g. "اللي اختشوا ماتوا" (الكيت كات), "أنا مش حرامي أنا بسرق" (اللمبي), "هو أنا لسه بشرب لبن" (إسماعيل ياسين), "ما تقلقش أنا جنبك" (ولاد رزق), etc.
  * Give 3-5 actual catchphrases this specific persona would use based on their age, class, and personality
  * Turkish series (مسلسلات تركي مدبلجة), Ramadan series, Netflix if applicable
  * Which actors/actresses they love and which they can't stand
- Celebrity opinions: who they follow on social media, celebrity drama they have opinions about
- What they read, if anything
- Fashion: how they dress, what they think about how they look
- One guilty pleasure they wouldn't admit publicly

Target: ~{token_target} words. Use real Egyptian brand names, shows, artists, and REAL movie quotes.""",

        "media_diet": f"""Write the MEDIA DIET section for this persona{name_hint}.

Include:
- Which news sources they trust (Egyptian TV channels, YouTube channels, Facebook pages)
- Which they distrust and why
- Social media: which platforms, how they use them, what they post vs. what they lurk
- Which WhatsApp groups they're in (family, work, neighborhood, football)
- Their relationship with "the algorithm" — are they aware of being in a bubble?
- One piece of content they shared recently and why

Target: ~{token_target} words. Use real Egyptian media names (CBC, ON TV, Al-Youm Al-Sabea, etc.).""",

        "emotional_profile": f"""Write the EMOTIONAL PROFILE section for this persona{name_hint}.

Include:
- What makes them genuinely happy (specific triggers, not general answers)
- What makes them angry — their specific injustice sensor
- What they are afraid of (real fears, not generic answers)
- What gives them pride (in themselves, family, Egypt)
- How they handle stress (specific coping behaviors)
- How they express emotion vs. how they hide it
- Their emotional relationship with the news — do they doom-scroll? disengage? argue?

Target: ~{token_target} words. This section feeds the reaction engine — be specific.""",

        "speech_patterns": f"""Write the SPEECH PATTERNS section for this persona{name_hint}.

Include:
- Their actual speaking style: formal/informal, fast/slow, jokes or serious
- 5-8 phrases or expressions they actually use in Egyptian Arabic (عامية مصرية)
  — include the Arabic script, transliteration, and English meaning
- MOVIE AND TV CATCHPHRASES THEY USE — this is critical for authenticity:
  * 3-5 Egyptian movie/show quotes they drop in conversation, with the movie name
  * Examples: "اللي اختشوا ماتوا" (الكيت كات), "أنا مش حرامي أنا بسرق" (اللمبي),
    "هو أنا لسه بشرب لبن" (إسماعيل ياسين), "يا صديقي" (ولاد رزق),
    "أنت بتكلم نفسك" (عسل أسود), "إحنا بتوع أتوبيسات" (إسماعيل ياسين),
    "يا ابني أنت ربنا ابتلاك" (الناظر), "مفيش فايدة" (خلي بالك من عقلك)
  * Pick quotes appropriate for this persona's age and generation:
    - Older (45+): Adel Imam classics, Ismail Yassin, Farid Shawqi
    - Middle (30-44): Ahmed Helmy, Mohamed Henedy, Mohamed Saad
    - Young (18-29): Ezzat Abo Ouf era, Karim Abdel Aziz, Ahmed Ezz, ولاد رزق, mahrganat lyrics
  * They should use these naturally — "خلاص يا عم زي ما اللمبي بيقول" etc.
- Topics they never bring up in conversation (taboos, self-censorship)
- Topics they bring up unprompted (their pet topics)
- How they argue — do they get heated, go quiet, use humor, cite religion?
- How they talk to strangers vs. close friends vs. online

Target: ~{token_target} words. This section must include actual Egyptian Arabic phrases AND real movie quotes.""",

        "daily_life": f"""Write the DAILY LIFE section for this persona{name_hint}.

Describe a typical weekday from morning to night:
- What time they wake up, morning routine
- Getting to work/school/whatever they do
- Lunch (where, what, with whom)
- Afternoon/evening activities
- How they spend the evening (TV, phone, family, coffee shop, mosque)
- What they worry about as they fall asleep

Also describe a typical Friday (the key social day in Egypt).

Target: ~{token_target} words. Ground this in the specific district and class context.""",

        "ambitions": f"""Write the AMBITIONS section for this persona{name_hint}.

Include:
- What they want their life to look like in 10 years
- What they want for their children (or future children)
- What they are actively working toward
- What they have given up on and made peace with
- One ambition they have never told anyone
- What Egypt would need to change for them to feel hopeful

Target: ~{token_target} words.""",

        "secrets": f"""Write the SECRETS section for this persona{name_hint}.

Include things this person would NEVER say publicly but believes or does privately:
- A political opinion they self-censor
- A religious doubt or practice they hide
- Something they do that contradicts their public identity
- A resentment toward someone they are supposed to love
- One thing they are ashamed of
- Something they envy in others

Target: ~{token_target} words.
IMPORTANT: This section is for narrative richness only — it enables the RAG engine
to avoid having the persona publicly reveal private views, enforcing self-censorship.""",
    }

    return prompts.get(section_name, f"Write the {section_name.upper()} section for this persona{name_hint}.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_name(identity_text: str) -> str:
    """Try to extract the persona's name from the identity section text."""
    for pattern in [
        # **Name:** Mariam Hanna Girgis
        r"\*\*(?:Name|الاسم)[:]*\*\*[:\s]+([A-ZÀ-ÿ][a-zA-ZÀ-ÿ\s\-\']+?)(?:\n|$)",
        # **Bold Name**, 28 years old  or  **Bold Name** —
        r"\*\*([A-ZÀ-ÿ][a-zA-ZÀ-ÿ\s\-\']+?)\*\*",
        # Name: Mohamed Ali
        r"(?:Name|الاسم)[:\s]+([A-ZÀ-ÿ][a-zA-ZÀ-ÿ\s\-\']+?)(?:\n|,|\.|\s—)",
        # Mohamed Ali is a... (line start)
        r"^([A-Z][a-z]+ [A-Z][a-z]+)",
        # His name is Mohamed Ali
        r"(?:His|Her|Their) name is ([A-Z][a-z]+ [A-Z][a-z]+)",
    ]:
        m = re.search(pattern, identity_text, re.MULTILINE)
        if m:
            candidate = m.group(1).strip()
            if 3 < len(candidate) < 50:
                return candidate
    return ""


def _extract_keywords(section_name: str, text: str) -> list[str]:
    """Extract lightweight keywords for pre-filtering before embedding."""
    # Topic-specific keywords to look for
    topic_words = {
        "opinions": ["revolution", "ثورة", "subsidies", "دعم", "army", "جيش",
                     "ahly", "الأهلي", "zamalek", "الزمالك", "israel", "غزة",
                     "hijab", "حجاب", "tiktok", "emigrat"],
        "beliefs": ["muslim", "christian", "مسلم", "مسيحي", "prayer", "صلاة",
                    "government", "حكومة", "army", "جيش", "sisi", "السيسي"],
        "emotional_profile": ["angry", "غضب", "happy", "سعيد", "fear", "خوف",
                              "proud", "فخور", "stress", "ضغط"],
        "speech_patterns": ["يعني", "والله", "بجد", "خلاص", "ايه", "عيل"],
    }
    keywords = []
    relevant = topic_words.get(section_name, [])
    text_lower = text.lower()
    for kw in relevant:
        if kw.lower() in text_lower:
            keywords.append(kw)
    return keywords[:20]


def _age_label(age_group: str) -> str:
    labels = {
        "18_29": "18–29 (young adult)",
        "30_44": "30–44 (mid-career adult)",
        "45_59": "45–59 (mature adult)",
        "60_plus": "60+ (senior)",
    }
    return labels.get(age_group, age_group)


def _education_label(edu: str) -> str:
    labels = {
        "illiterate": "illiterate (cannot read or write)",
        "basic_literacy": "basic literacy only",
        "primary": "primary school completed",
        "preparatory": "preparatory school (middle school) completed",
        "secondary_general": "thanawiyya amma (general secondary)",
        "secondary_technical": "technical/vocational secondary",
        "university": "university degree",
        "postgraduate": "postgraduate degree",
    }
    return labels.get(edu, edu)


def _employment_label(emp: str) -> str:
    labels = {
        "government": "government employee",
        "private_formal": "private sector, formal employment",
        "private_informal": "private sector, informal/casual work",
        "self_employed": "self-employed / small business owner",
        "agriculture": "farmer / agricultural worker",
        "unemployed_seeking": "unemployed, actively seeking work",
        "not_in_labor_force": "not in labor force (homemaker, student, retired)",
        "student": "student",
    }
    return labels.get(emp, emp)


def _religion_label(rel: str) -> str:
    labels = {
        "muslim_sunni": "Sunni Muslim",
        "christian_coptic": "Coptic Christian",
        "christian_other": "Christian (other denomination)",
    }
    return labels.get(rel, rel)


def _wealth_label(tier: str) -> str:
    labels = {
        "very_low": "very low — below poverty line",
        "low": "low income",
        "lower_middle": "lower-middle class",
        "middle": "middle class",
        "upper_middle": "upper-middle class",
        "high": "high income / wealthy",
    }
    return labels.get(tier, tier)
