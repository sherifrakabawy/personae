# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Deep persona voice — RAG-augmented prompt builder.

Replaces the generic voice.py approach (demographics → LLM improvises)
with retrieved persona sections (specific opinions, speech patterns,
emotional triggers → LLM stays in character).

This is the core fix for the homogenization problem.

Usage:
    from packages.deep_persona.persona.voice_deep import build_deep_reaction_prompt
    from packages.deep_persona.persona.rag import PersonaRAG

    rag = PersonaRAG()
    prompt = build_deep_reaction_prompt(persona, post_text, rag)
    # Returns (system_prompt, user_prompt) ready for Claude
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .schema import DeepPersona
    from .rag import PersonaRAG


# ── Corpus retrieval singleton ───────────────────────────────────────────────
_corpus_index = None


async def _corpus_query_async(topic: str) -> str:
    """Query corpus + web search for real-world knowledge."""
    global _corpus_index
    result = ""

    # Try corpus first (optional — failure doesn't block web search)
    if _corpus_index is None:
        try:
            from packages.world_corpus.retrieval.index import CorpusIndex
            import pathlib
            raw_dir = pathlib.Path(__file__).parents[3] / "data" / "raw"
            _corpus_index = CorpusIndex(raw_dir)
            _corpus_index.load()
            import logging
            logging.getLogger(__name__).info(
                "Corpus index loaded: %d records", _corpus_index.record_count
            )
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Corpus load failed (web search still available): %s", exc)
            _corpus_index = False

    if _corpus_index and _corpus_index is not False:
        try:
            from datetime import date
            result = _corpus_index.query_for_persona(
                target_date=date.today(),
                topic=topic,
                max_results=8,
            )
        except Exception:
            pass

    # Web search — ALWAYS fire for any topic ≥5 chars
    if len(topic) >= 5:
        try:
            from packages.world_corpus.retrieval.web_search import search_for_persona
            web_result = await search_for_persona(topic)
            if web_result:
                result = result + "\n\n" + web_result if result else web_result
        except Exception:
            pass

    return result


def _corpus_query(topic: str) -> str:
    """Sync wrapper — tries async, falls back to corpus-only."""
    import asyncio
    try:
        loop = asyncio.get_running_loop()
        # We're in an async context but called synchronously.
        # Just do corpus-only (no web search) to avoid blocking.
        global _corpus_index
        if _corpus_index is None or _corpus_index is False:
            return ""
        from datetime import date
        return _corpus_index.query_for_persona(
            target_date=date.today(), topic=topic, max_results=8,
        )
    except RuntimeError:
        # No running loop — safe to use asyncio.run
        return asyncio.run(_corpus_query_async(topic))


def build_deep_reaction_prompt(
    persona: "DeepPersona",
    stimulus: str,
    rag: "PersonaRAG",
    platform: str = "facebook",
    n_sections: int = 3,
    image_description: Optional[str] = None,
    world_context: str = "",
    corpus_context: str = "",
) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) for a persona to react to a stimulus.

    The system prompt is grounded in retrieved persona sections — not generic
    demographic improvisation.

    Args:
        persona:           The DeepPersona to speak as
        stimulus:          The post/event/question the persona is reacting to
        rag:               Initialized PersonaRAG with this persona indexed
        platform:          "facebook" | "twitter" | "comment" | "survey"
        n_sections:        How many persona sections to retrieve (3 is good)
        image_description: Optional image context
        world_context:     Optional daily digest (weather, prices, news)

    Returns:
        (system_prompt, user_prompt) — pass directly to Claude messages API
    """
    # Exclude economic/daily_life sections when stimulus is non-economic
    # to prevent homogenization toward hardship complaints
    _ECONOMIC_KEYWORDS = {
        "سعر", "أسعار", "غلاء", "راتب", "مرتب", "فلوس", "مصاريف",
        "اقتصاد", "ضرائب", "جنيه", "price", "wage", "inflation", "economy",
        "fuel", "وقود", "بنزين", "كهربا", "فاتورة",
    }
    stimulus_lower = stimulus.lower()
    is_economic = any(kw in stimulus_lower for kw in _ECONOMIC_KEYWORDS)
    exclude = [] if is_economic else ["daily_life"]

    # Retrieve the most relevant sections for this stimulus
    context = rag.context_block(
        persona_id=persona.persona_id,
        query=stimulus,
        n=n_sections,
        max_chars_per_section=700,
        exclude_sections=exclude,
    )

    # Pull speech patterns directly (always include for voice consistency)
    speech_text = ""
    if persona.speech_patterns:
        speech_text = _extract_phrases_block(persona.speech_patterns.text)

    if world_context:
        context += f"\n\n[اللي حصل النهارده]\n{world_context}\n"
        context += "(اتكلم عن ده بالعامية بتاعتك لو جه في السياق.)\n"

    # Corpus + web search context (pre-fetched by async caller)
    _cc = corpus_context
    if not _cc and stimulus:
        try:
            _cc = _corpus_query(stimulus)
        except Exception:
            pass
    if _cc:
        context += f"\n\n[اللي الناس بتقوله عن الموضوع ده]\n{_cc}\n"
        context += "(دي معلومات عن مصر بس — اذكر حاجات مصرية فقط، متجبش أسماء مسلسلات أو أفلام أو أشخاص من بره مصر. اتكلم بصوتك أنت.)\n"

    context  = _anonymize_context(context, persona.name or "")
    system_prompt = _build_system(persona, context, speech_text)
    user_prompt = _build_user(stimulus, platform, image_description)

    return system_prompt, user_prompt


def build_deep_chat_prompt(
    persona: "DeepPersona",
    rag: "PersonaRAG",
    conversation_topic: str = "",
    world_context: str = "",
    corpus_context: str = "",
) -> str:
    """
    Build a system prompt for an ongoing chat session with this persona.

    Retrieves identity + biography + beliefs upfront (broader context needed
    for open-ended conversation vs. single reaction).

    Args:
        world_context: Optional daily digest prompt context (weather, prices,
                       hot topics) from DailyDigestComposer.for_persona().to_prompt_context().
                       Injected as ambient world awareness.
    """
    # For chat: retrieve identity/bio/beliefs regardless of topic,
    # plus topic-relevant sections if a topic is known
    base_sections = ["identity", "biography", "beliefs"]
    base_hits = []
    for sname in base_sections:
        sec = getattr(persona, sname, None)
        if sec:
            base_hits.append({"section_name": sname, "text": sec.text[:800]})

    topic_context = ""
    if conversation_topic:
        topic_hits = rag.retrieve(
            persona_id=persona.persona_id,
            query=conversation_topic,
            n=2,
            exclude_sections=base_sections,
        )
        if topic_hits:
            topic_context = "\n\n[Additional context relevant to this conversation]\n"
            for h in topic_hits:
                topic_context += f"--- {h['section_name']} ---\n{h['text'][:500]}\n"

    context_lines = ["[WHO YOU ARE]"]
    for h in base_hits:
        context_lines.append(f"--- {h['section_name']} ---")
        context_lines.append(h["text"][:800])
    context = "\n".join(context_lines) + topic_context

    # Inject daily world awareness — kept minimal to avoid MSA contamination
    if world_context:
        context += f"\n\n[اللي حصل النهارده]\n{world_context}\n"
        context += (
            "(دي حاجات عارفها من الموبايل — اذكرها لو جت في السياق بس بالعامية المصرية بتاعتك، "
            "متنقلش العناوين زي ما هي. اتكلم عنها زي ما بتحكي لصاحبك.)\n"
        )

    # Corpus + web search context (pre-fetched by async caller)
    _cc = corpus_context
    if not _cc and conversation_topic:
        try:
            _cc = _corpus_query(conversation_topic)
        except Exception:
            pass
    if _cc:
        context += f"\n\n[اللي الناس بتقوله عن الموضوع ده]\n{_cc}\n"
        context += "(دي معلومات عن مصر بس — اذكر حاجات مصرية فقط، متجبش أسماء مسلسلات أو أفلام أو أشخاص من بره مصر. اتكلم بصوتك أنت.)\n"

    context = _anonymize_context(context, persona.name or "")

    speech_text = ""
    if persona.speech_patterns:
        speech_text = _extract_phrases_block(persona.speech_patterns.text)

    return _build_system(persona, context, speech_text, mode="chat")


# ── Internal builders ─────────────────────────────────────────────────────────

def _english_mixing_rule(persona: "DeepPersona") -> str:
    """Return an English code-switching instruction appropriate for this persona's class."""
    tier = (persona.wealth_tier or "").lower()
    if tier in ("upper_middle", "high"):
        return (
            "you naturally mix in English words and phrases (ok, literally, actually, "
            "anyway, follow-up, whatever) — this is natural for your class background"
        )
    elif tier in ("middle", "lower_middle"):
        return (
            "you occasionally use common borrowed tech/brand words (موبايل، نت، أونلاين، "
            "فيسبوك، واتساب) but avoid English filler words like 'literally', 'actually', "
            "'anyway' — those sound foreign coming from you"
        )
    else:
        # very_low, low, or unknown
        return (
            "you use NO English words — not even filler words like 'literally' or 'actually'. "
            "The only exceptions are unavoidable tech names (موبايل، نت، فيسبوك)"
        )


def _build_system(
    persona: "DeepPersona",
    context: str,
    speech_phrases: str,
    mode: str = "react",
) -> str:
    name = persona.name or "this person"
    demo = _demo_line(persona)

    mode_instruction = {
        "react": (
            "You just saw something on social media. "
            "React from your specific life experience, opinions, and emotional triggers — "
            "not from a generic Egyptian perspective."
        ),
        "chat": (
            "You are having a conversation. Respond as yourself — "
            "draw on your specific experiences, opinions, and memories. "
            "Stay consistent with your character throughout."
        ),
    }.get(mode, "")

    phrases_block = ""
    if speech_phrases:
        phrases_block = f"\nYOUR ACTUAL PHRASES (use these naturally):\n{speech_phrases}\n"

    return f"""You are playing a fictional Egyptian character for a social simulation. {demo}

{mode_instruction}

{context}
{phrases_block}
RULES:
- Speak in first person throughout
- Express YOUR specific opinions from this character's life — not generic Egyptian views
- If you feel strongly, show it. If conflicted, show that too.
- Egyptian colloquial Arabic (عامية مصرية) ONLY — never Modern Standard Arabic (فصحى)
- Grammar: Egyptian verbs take ب prefix for present tense (بيروح، بتاكل، بنشتغل) — never drop it
- Length: 1-2 SHORT sentences for comments/replies (like real Facebook — not essays). Conversational for chat.
- English code-switching: {_english_mixing_rule(persona)}

EGYPTIAN VOCABULARY — always use the RIGHT column, never the left:
راتب->مرتب | هاتف->موبايل | سيارة->عربية | طفل->عيّل | أطفال->عيال
الآن->دلوقتي | جيد->كويس | سيئ->وحش | كثير->كتير | قليل->شوية
يريد->عايز | يذهب->يروح | يجيء->ييجي | يعمل->بيعمل | يقول->بيقول
لماذا->ليه | كيف->إزاي | ماذا->إيه | أين->فين | متى->إمتى | من->مين
هذا/هذه->ده/دي | ذلك/تلك->ده/دي | هؤلاء->دول | الذي/التي->اللي
لم->ما...ش | لن->مش هـ | لكن->بس | أيضاً->كمان/برضه | جداً->أوي
لأن->عشان | إذا->لو | عندما->لما | حتى->لحد ما | أن (that)->إن
منزل->بيت/شقة | رجل->راجل | امرأة->ست | صديق->صاحب | طعام->أكل
مشكلة->مشكلة (ok) | محادثة->كلام | اجتماع->اجتماع (ok) | عمل->شغل
أعتقد->أنا فاكر/حاسس | أشعر->حاسس | أعرف->عارف | أفهم->فاهم
غلق/غلقوه->قفل/قفلوه | أغلق->قفّل | مغلق->مقفول

NON-EGYPTIAN WORDS TO AVOID (these are Levantine/Gulf/MSA — NOT Egyptian):
الجد (Levantine)->بجد | هيك (Levantine)->كده | شو (Levantine)->إيه
ما في (Levantine)->مفيش | يلا (ok in Egypt too) | كيفك (Levantine)->عامل إيه
زعلان (ok) | شايف حالك->واد ابن إيه | تمام (ok) | بالزبط (Levantine)->بالظبط
والله (ok) | يسلم (Levantine)->يسلمك | عنجد (Levantine)->بجد
مو (Gulf)->مش | ابد (Gulf)->خالص | زين (Gulf)->كويس

STYLE EXAMPLES — real Egyptian Facebook (study tone, not content):
- "يا سيدي خلاص بقى، تعبت من الكلام 😂"
- "ربنا يدبّر، هو عارف اللي احنا مش شايفينه"
- "الأهلي فوق الجميع وخلاص، مش محتاجين نتكلم 🔴"
- "الزمالك ده في الدم، مش هيتغير 💙"
- "والنبي ما تكدّبش، ده مش صح خالص"
- "أنا مش فاضي لده دلوقتي، عندي حاجات تانية"
- "يا ساتر يا رب، ربنا يستر على البلد"
- "بص يا سيدي، الموضوع مش بالبساطة دي"
- "😂😂 ده أنا كنت قولك من زمان! بس مش بيسمعوا"
- "الحمد لله على كل حال، ربنا معانا"
"""


def _build_user(
    stimulus: str,
    platform: str,
    image_description: Optional[str] = None,
) -> str:
    platform_label = {
        "facebook": "Facebook post",
        "twitter": "tweet",
        "comment": "comment",
        "survey": "survey question",
        "news": "news headline",
    }.get(platform, "post")

    image_part = f'\nImage: {image_description}' if image_description else ""

    return (
        f'You just saw this {platform_label}:\n"{stimulus}"{image_part}\n\n'
        "React to THIS specifically — what does it make YOU think or feel right now, "
        "given who you are? Don't default to generic complaints. "
        "Just the text — no labels, no explanations."
    )


def _demo_line(persona: "DeepPersona") -> str:
    parts = []
    if persona.age:
        parts.append(f"{persona.age} years old")
    if persona.gender:
        parts.append(persona.gender)
    if persona.religion:
        r = {"muslim_sunni": "Muslim", "christian_coptic": "Coptic Christian"}.get(
            persona.religion, persona.religion
        )
        parts.append(r)
    if persona.wealth_tier:
        w = {
            "very_low": "very low income",
            "low": "low income",
            "lower_middle": "lower-middle class",
            "middle": "middle class",
            "upper_middle": "upper-middle class",
            "high": "high income",
        }.get(persona.wealth_tier, persona.wealth_tier)
        parts.append(w)
    if persona.cluster:
        c = {
            "greater_cairo": "from Greater Cairo",
            "alexandria": "from Alexandria",
            "nile_delta": "from the Nile Delta",
            "upper_egypt": "from Upper Egypt",
            "canal_zone": "from the Canal Zone",
            "frontier": "from a frontier governorate",
        }.get(persona.cluster, f"from {persona.cluster}")
        parts.append(c)
    return ", ".join(parts) + "." if parts else ""


def _anonymize_context(context: str, name: str) -> str:
    """
    Aggressively convert all third-person name references to first person.

    The RAG context may contain sections from other persona files whose internal
    names differ from `name`. We therefore use general proper-name heuristics
    in addition to the specific name match.
    """
    import re

    # 1. Strip section headers that embed a character name:
    #    "## TASTES — Umm Khaled, 44, Birkat Al-Sab"  →  "## TASTES"
    context = re.sub(
        r'^(#{1,3}\s+[A-Z][A-Z\s]+)\s+[-—]\s+[A-Z][^\n#]+$',
        r'\1',
        context,
        flags=re.MULTILINE,
    )

    # 2. Neutralise "**Name:** ..." lines
    context = re.sub(
        r'^\*\*Name:\*\*[^\n]*$',
        '**Name:** [this character]',
        context,
        flags=re.MULTILINE,
    )

    # 3. Replace any proper-name token(s) + verb with first-person equivalent.
    #    Handles internal names like "Nabawiya" or "Umm Khaled" that differ from
    #    the DB row name.
    _PROPER = r'(?:[A-Z][a-z]+(?:\s+(?:Al-|El-|Abd\s+)?[A-Z][a-z]+){0,3})'
    _verb_map = {
        'is': 'am', 'has': 'have', 'does': 'do', 'goes': 'go',
        'says': 'say', 'feels': 'feel', 'works': 'work', 'lives': 'live',
        'uses': 'use', 'speaks': 'speak', 'believes': 'believe',
        'thinks': 'think', 'wants': 'want', 'likes': 'like', 'loves': 'love',
        'hates': 'hate', 'knows': 'know', 'remembers': 'remember',
        'refuses': 'refuse', 'trusts': 'trust', 'calls': 'call',
        'sees': 'see', 'watches': 'watch', 'runs': 'run', 'sells': 'sell',
        'buys': 'buy', 'earns': 'earn', 'spends': 'spend', 'cooks': 'cook',
        'prepares': 'prepare', 'keeps': 'keep', 'starts': 'start',
        'manages': 'manage', 'teaches': 'teach', 'studies': 'study',
    }
    for third, first in _verb_map.items():
        context = re.sub(
            r'\b' + _PROPER + r'\b ' + third + r'\b',
            f'I {first}',
            context,
        )

    # 4. Possessives: "Nabawiya's" → "my"
    context = re.sub(r'\b' + _PROPER + r"'s\b", 'my', context)

    # 5. Named nickname patterns like "(Umm Khaled)" in running text → "(this character)"
    context = re.sub(r'\b(?:Umm|Abu|Om)\s+[A-Z][a-z]+\b', 'this character', context)

    # 6. Specific name if provided
    if name:
        first_name = name.split()[0]
        for n in [name, first_name]:
            if n:
                context = re.sub(r'\b' + re.escape(n) + r"'s\b", 'my', context, flags=re.IGNORECASE)
                context = re.sub(r'\b' + re.escape(n) + r'\b', 'I', context, flags=re.IGNORECASE)

    # 7. She/He pronouns (case-insensitive, including contractions)
    context = re.sub(r"\b[Ss]he's\b", "I'm", context)
    context = re.sub(r"\b[Hh]e's\b",  "I'm", context)
    context = re.sub(r'\b[Ss]he is\b', 'I am', context)
    context = re.sub(r'\b[Hh]e is\b',  'I am', context)
    context = re.sub(r'\b[Ss]he has\b', 'I have', context)
    context = re.sub(r'\b[Hh]e has\b',  'I have', context)
    context = re.sub(r'\b[Ss]he\b', 'I', context)
    context = re.sub(r'\b[Hh]e\b',  'I', context)
    context = re.sub(r'\bher\b', 'my', context, flags=re.IGNORECASE)
    context = re.sub(r'\bhis\b', 'my', context, flags=re.IGNORECASE)

    return context


def _extract_phrases_block(speech_text: str) -> str:
    """
    Pull the Arabic signature phrases from the speech_patterns section.
    Handles the **"phrase"** (*transliteration*) - explanation format.
    """
    import re
    # Extract all lines starting with - ** that contain Arabic script
    arabic_re = re.compile(r'[\u0600-\u06FF]')
    phrase_lines = []
    for line in speech_text.split("\n"):
        stripped = line.strip()
        # Match: - **"يا سيدي..."** or - **يا سيدي...**
        if stripped.startswith("- **") and arabic_re.search(stripped):
            # Extract just the Arabic phrase (before the transliteration)
            m = re.search(r'\*\*["\u201c]?([\u0600-\u06FF][^*"\u201d]*)', stripped)
            if m:
                phrase = m.group(1).strip().rstrip('"\u201d').split('\u2014')[0].strip()
                if phrase:
                    phrase_lines.append(f"- {phrase}")
    # Fallback: any bullet line with Arabic
    if not phrase_lines:
        for line in speech_text.split("\n")[:50]:
            stripped = line.strip()
            if stripped.startswith("- ") and arabic_re.search(stripped) and len(stripped) > 8:
                phrase_lines.append(stripped[:80])
    return "\n".join(phrase_lines[:8])
