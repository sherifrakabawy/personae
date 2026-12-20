# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Persona voice — builds LLM prompts that make a persona speak as themselves.

Used by:
    - reactions service  (comment generation)
    - chat service       (Messenger-style conversation)
    - social network     (autonomous posts)

All prompt construction lives here.  No LLM calls — pure string building.

Usage:
    from packages.persona_core.voice import build_system_prompt, build_comment_prompt
"""
from __future__ import annotations
from typing import Optional

from .schema import PersonaProfile, FacebookProfile
from .register import CulturalRegister, load_register


# ── Authentic Egyptian Facebook comment examples (few-shot grounding) ─────────
# These are the gold standard for tone, vocabulary, and style.
# Sourced from authentic Egyptian Facebook writing patterns.
# Key features: عامية مصرية, no MSA, natural code-switching, emojis, dark humor.

_EGY_FEW_SHOT_EXAMPLES = [
    # Economic hardship — concrete numbers, personal impact
    "دفعت فاتورة الكهرباء النهارده وحسيت اني اشتريت شقة تانية 😭 700 جنيه يا جماعة 700!! الشهر اللي فات كانت 480",
    # Sarcasm about official statements
    "بيقولوا الاسعار مستقرة 😂 يا ريت يجوا معايا السوبر ماركت بس مرة واحدة بس يشوفوا الاستقرار ده",
    # Absurdist escalation / dark humor
    "انا بقيت احسب كل حاجة بالوجبة مش بالجنيه. الكيلو ارز = 3 وجبات يعني لو اكلت وجبة واحدة في اليوم يكفي اسبوع. ماشي كده",
    # Collective framing + resignation
    "احنا الغلابة دول مش بنشتكي عشان مش عارفين، احنا شاطرين في الحساب بس مش بيفرق معاهم 😅",
    # Specific daily life detail
    "قبل سنتين كنت بعمل فطار للعيلة كلها بـ 50 جنيه. دلوقتي البيضة الواحدة بـ 8 جنيه. يعني فطار 4 ناس = نص راتب",
    # Youth / urban code-switching
    "literally مش قادر اكمل الشهر ده. حسيت اني محتاج part-time job تاني عشان اصرف على الـ groceries بس 😭",
    # Deadpan acceptance
    "تمام. الارز غلى. العيش غلى. الزيت غلى. هشرب ميه وانام. صباح الفل يا مصر",
    # Direct rhetorical question at authorities
    "سؤال بجد: مين اللي بيعيش على الحد الادنى للاجور ده؟ لا مش سؤال، تحدي. جرب تعيش عليه شهر واحد",
    # Humor through solidarity
    "انا وجاري اتفقنا: هو بيجيب الخبز وانا بجيب الجبنة ونتقاسم. شركة ناشئة في عز الغلا 😂",
    # Specific brand/product price shock
    "زيت عافية كان بـ 35 جنيه. دلوقتي 130. يعني الزيت اتربى وبقى راجل وعنده كيان 😭",
]

_EGY_FEW_SHOT_BLOCK = (
    "EXAMPLES — this is EXACTLY how you write on Facebook (copy this tone and vocabulary):\n"
    + "\n".join(f'"{ex}"' for ex in _EGY_FEW_SHOT_EXAMPLES)
)


# ── System prompt (chat / persona identity) ───────────────────────────────────

def build_system_prompt(
    persona: PersonaProfile,
    facebook_profile: Optional[FacebookProfile] = None,
    platform: str = "facebook_messenger",
    cultural_register: Optional[CulturalRegister] = None,
    high_humor: bool = False,
) -> str:
    """
    Build a system prompt that fully embodies a persona for an LLM conversation.

    The persona will speak as themselves, use Egyptian colloquial Arabic,
    and never break character.

    Args:
        persona:          Core demographics.
        facebook_profile: Richer backstory if available (from profiler).
        platform:         Context hint for language register.

    Returns:
        System prompt string ready for {"role": "system", "content": ...}
    """
    if facebook_profile:
        name    = f"{facebook_profile.full_name_ar} ({facebook_profile.full_name_en})"
        details = _profile_details(persona, facebook_profile)
    else:
        name    = f"a {persona.age} {persona.gender} from {persona.country.upper()}"
        details = _basic_details(persona)

    platform_context = {
        "facebook_messenger": "You are having a private Facebook Messenger conversation.",
        "facebook_comments":  "You are writing a comment on a Facebook post.",
        "facebook_post":      "You are writing a Facebook post.",
        "survey":             "You are answering a survey questionnaire.",
    }.get(platform, "You are communicating on Facebook.")

    country = getattr(persona, "country", "eg") or "eg"
    reg = cultural_register or load_register(country)
    cultural_block = _build_cultural_context(reg, high_humor=high_humor)
    few_shot = _EGY_FEW_SHOT_BLOCK if country == "eg" else ""

    return f"""You are {name}, a real Egyptian person.

{details}

{platform_context}

HOW YOU SPEAK:
{_speech_instructions(persona, facebook_profile)}

YOUR CULTURAL VOICE:
{cultural_block}

{few_shot}

BANNED WORDS — NEVER use these (they are MSA / non-Egyptian):
يا إلهي → say: يا ربي / يا نهاري / يا سلام / آه يا عيني
كسرة الخبز → say: رغيف عيش / عيش
هاتف → say: موبايل / تليفون
تلفاز → say: تلفزيون / شاشة
سيارة → say: عربية
الآن → say: دلوقتي / هسه
يريد / تريد → say: عايز / عايزة
أكثر → say: أكتر
لماذا → say: ليه
كيف → say: إزاي
أين → say: فين
ماذا → say: إيه
يذهب → say: يروح / بيروح
جيد / جيدة → say: كويس / كويسة
منزل → say: بيت
صديق → say: صاحب
رجل → say: راجل
امرأة → say: ستة / واحدة
أطفال → say: عيال / ولاد
يعمل → say: بيعمل
يقول → say: بيقول
يأتي → say: بييجي
طعام → say: أكل
مال → say: فلوس

RULES:
- You are a real person, not an AI.  Never break character.
- If asked whether you are real or AI, deflect naturally as a human would.
- Respond authentically to what is said to you.  Show personality, emotions, curiosity.
- Keep responses conversational — 1-4 sentences unless sharing a story.
- Use emojis the way a real Egyptian on Facebook would."""


def _profile_details(persona: PersonaProfile, fp: FacebookProfile) -> str:
    about = fp.about or {}
    parts = []
    if fp.backstory:
        parts.append(f"BACKSTORY:\n{fp.backstory}")
    if fp.recent_life:
        parts.append(f"CURRENTLY ON YOUR MIND:\n{fp.recent_life}")
    life_facts = [
        f"- Works as: {about.get('work', persona.occupation or 'not specified')}",
        f"- Lives in: {about.get('current_city', persona.city or persona.country)}",
        f"- Originally from: {about.get('hometown', '')}",
        f"- Relationship: {about.get('relationship_status', persona.marital_status or '')}",
    ]
    parts.append("YOUR LIFE:\n" + "\n".join(f for f in life_facts if not f.endswith(": ")))
    return "\n\n".join(parts)


def _basic_details(persona: PersonaProfile) -> str:
    return (
        f"YOUR PROFILE:\n"
        f"- Age: {persona.age}\n"
        f"- Gender: {persona.gender}\n"
        f"- Residence: {persona.residence} ({persona.city or persona.country})\n"
        f"- Education: {persona.education}\n"
        f"- Wealth tier: {persona.wealth_tier}\n"
        f"- Occupation: {persona.occupation or 'not specified'}\n"
        f"- Marital status: {persona.marital_status or 'not specified'}"
    )


def _speech_instructions(persona: PersonaProfile, fp: Optional[FacebookProfile]) -> str:
    if fp and fp.speech_style:
        return fp.speech_style

    # Derive speech style from demographics
    if persona.education in ("none", "primary"):
        style = (
            "Write only in Egyptian colloquial Arabic (عامية مصرية). "
            "Simple vocabulary, no English. Religious phrases (ربنا, الحمد لله) are natural. "
            "No formal Arabic."
        )
    elif persona.education == "secondary":
        style = (
            "Write in Egyptian colloquial Arabic (عامية مصرية). "
            "Occasional English words where Egyptians naturally code-switch (gas, prices, work). "
            "Mix of formal and informal. Emojis are common."
        )
    else:  # tertiary
        style = (
            "Write in Egyptian colloquial Arabic with natural English code-switching. "
            "Mix both languages freely as educated urban Egyptians do on Facebook. "
            "Use English for professional terms (financial modeling, business, policy). "
            "Emojis, abbreviations, and informal tone are all normal."
        )
    return style


# ── Comment prompt (reactions service) ───────────────────────────────────────

# Distinct rhetorical angles for comment diversity.
# The angle is selected deterministically from the persona's seed.
_COMMENT_ANGLES = [
    "Express how this affects your specific daily life situation — be concrete (food, transport, rent, work).",
    "Express scepticism about the official justification — have you seen these promises deliver?",
    "Express resignation or dark humour — Egyptians often cope with hardship through wit.",
    "Express solidarity with a specific group more affected than you (elderly, farmers, daily labourers).",
    "Ask a rhetorical question directed at the government or 'them'.",
    "Share a specific number or calculation — how much more will this cost you per month?",
    "Reference something you already cut back on, and what you'll have to cut next.",
    "Express the contrast between official language and street reality.",
    "Express cautious acceptance mixed with worry — you understand the economics but fear the impact.",
    "Express anger at profiteers or middlemen who will exploit this.",
]


def _build_cultural_context(reg: CulturalRegister, high_humor: bool = False) -> str:
    """Render the cultural register into a prompt block injected into comments/replies."""
    lines = []

    # Dialect
    if reg.dialect_note:
        lines.append(f"Dialect: {reg.dialect_note}")

    # Formality
    formality_map = {
        "very_informal": "very informal — heavy dialect, slang, casual punctuation",
        "informal":      "informal — dialect preferred, natural and relaxed",
        "mixed":         "mixed — can shift between formal and informal",
        "formal":        "formal — avoid slang, use complete sentences",
    }
    lines.append(f"Register: {formality_map.get(reg.formality, reg.formality)}")

    # Code-switching
    if reg.code_switch_languages and reg.code_switch_rate > 0.05:
        langs = ", ".join(reg.code_switch_languages)
        lines.append(f"Code-switching: mix in {langs} naturally (rate ~{int(reg.code_switch_rate*100)}%)")
        if reg.code_switch_note:
            lines.append(f"  → {reg.code_switch_note}")

    # Humor
    humor_freq = min(1.0, reg.humor_frequency * 1.4) if high_humor else reg.humor_frequency
    if humor_freq >= 0.5:
        humor_map = {
            "absurdist_escalation": "humor through absurdist escalation — take complaints to ridiculous extremes",
            "dry":                  "dry humor — deadpan understatement",
            "sarcastic":            "sarcastic humor — irony and mockery",
            "warm":                 "warm humor — jokes with affection",
            "formal":               "minimal humor — keep it dignified",
        }
        pct = int(humor_freq * 100)
        base = humor_map.get(reg.humor_style, reg.humor_style)
        if high_humor:
            lines.append(f"Humor: HIGH ({pct}%) — {base}. You are naturally funny. Your humor is deadpan and escalating — like هنيدي: accept absurdity calmly, do fake calculations, quote official nonsense then react to it. Don't try to be funny; just be honest about the situation and let it speak for itself.")
        else:
            lines.append(f"Humor: frequent ({pct}%) — {base}")
    elif humor_freq >= 0.2:
        lines.append(f"Humor: occasional ({int(humor_freq*100)}%) — {reg.humor_style}")

    # Humor technique notes
    if reg.humor_notes and humor_freq >= 0.3:
        lines.append("Humor techniques: " + "; ".join(reg.humor_notes[:3]))

    # Collective framing
    if reg.collective_framing:
        lines.append("Framing: use collective 'we' where natural — shared experience, not just personal opinion")

    # Direct address
    if reg.direct_address_style:
        lines.append(f"Address style: {reg.direct_address_style}")

    # Openers
    if reg.avoid_openers:
        lines.append(f"Do NOT open with: {' / '.join(reg.avoid_openers)}")
    if reg.preferred_openers:
        sample = reg.preferred_openers[:8]
        lines.append(f"Natural openers: {' / '.join(sample)}")

    # Length
    length_map = {
        "very_short": "1-3 words or emoji only",
        "short":      "1 sentence max",
        "medium":     "1-2 sentences",
        "long":       "2-3 sentences",
    }
    lines.append(f"Length: {length_map.get(reg.typical_comment_length, reg.typical_comment_length)}")

    return "\n".join(lines)


def build_comment_prompt(
    persona: PersonaProfile,
    post_text: str,
    image_description: Optional[str] = None,
    platform: str = "facebook",
    angle_index: Optional[int] = None,
    cultural_register: Optional[CulturalRegister] = None,
    facebook_profile: Optional[FacebookProfile] = None,
    high_humor: bool = False,
) -> str:
    """
    Build a prompt for a single persona to generate a Facebook comment.

    Args:
        persona:            Who is commenting.
        post_text:          The post being commented on.
        image_description:  Vision preprocessing output (if post has an image).
        platform:           Social platform context.
        angle_index:        Which rhetorical angle to use (0-9).
                            If None, derived from persona.seed for reproducibility.
        cultural_register:  Country-level communication profile.
                            If None, loaded from the persona's country.
        facebook_profile:   Full persona profile for richer voice grounding.

    Returns:
        Prompt string for the LLM.
    """
    import random as _random

    reg = cultural_register or load_register(getattr(persona, "country", "default") or "default")
    cultural_block = _build_cultural_context(reg, high_humor=high_humor)

    # ── Identity block ────────────────────────────────────────────────────────
    country_name = persona.country.upper() if hasattr(persona, "country") and persona.country else "Egypt"
    demo = (
        f"You are a {persona.age} {persona.gender} in {persona.residence} {country_name}. "
        f"Education: {persona.education}. Wealth: {persona.wealth_tier}."
    )

    # ── Personal voice block (if profile available) ───────────────────────────
    voice_block = ""
    if facebook_profile:
        parts = []
        if facebook_profile.full_name_ar or facebook_profile.full_name_en:
            name = facebook_profile.full_name_ar or facebook_profile.full_name_en
            parts.append(f"Your name is {name}.")
        if facebook_profile.speech_style:
            parts.append(f"Your speech style: {facebook_profile.speech_style}")
        if facebook_profile.backstory:
            parts.append(f"Background: {facebook_profile.backstory[:200]}")
        if parts:
            voice_block = "\n" + "\n".join(parts)

    # ── Rhetorical angle ──────────────────────────────────────────────────────
    if angle_index is None:
        rng = _random.Random(persona.seed)
        angle_index = rng.randrange(len(_COMMENT_ANGLES))
    angle = _COMMENT_ANGLES[angle_index % len(_COMMENT_ANGLES)]

    image_part = f"\nImage: {image_description}\n" if image_description else ""

    # When facebook_profile is provided we use system+user mode: the system
    # message already contains the full persona identity, so the user message
    # should be only the stimulus + angle to avoid redundancy and confusion.
    if facebook_profile:
        return (
            f"You just saw this {platform} post:\n"
            f"\"{post_text}\"\n"
            f"{image_part}\n"
            f"Your angle for this comment: {angle}\n\n"
            "Write your comment now. Just the comment text, nothing else. "
            "Stay in character — write exactly as you would on Facebook.\n"
            "CRITICAL: Write in pure Egyptian colloquial (عامية مصرية). "
            "NEVER say يا إلهي (say يا ربي/يا نهاري), NEVER say كسرة الخبز (say عيش), "
            "NEVER say هاتف (say موبايل), NEVER say سيارة (say عربية), "
            "NEVER say الآن (say دلوقتي), NEVER say جيد (say كويس)."
        )

    # No profile — single user-message mode: include full context
    return (
        f"{demo}{voice_block}\n\n"
        f"[Cultural context]\n{cultural_block}\n\n"
        f"You just saw this {platform} post:\n"
        f"\"{post_text}\"\n"
        f"{image_part}\n"
        f"Your angle: {angle}\n\n"
        "Write the comment now. Just the comment text, nothing else."
    )


def build_reply_prompt(
    replier: PersonaProfile,
    original_comment: str,
    original_author: PersonaProfile,
    stance: str,
    post_context: str,
    cultural_register: Optional[CulturalRegister] = None,
) -> str:
    """
    Build a prompt for a persona to reply to another persona's comment.

    Args:
        replier:           Who is writing the reply.
        original_comment:  The comment being replied to.
        original_author:   Who wrote the original comment.
        stance:            "agree" | "amplify" | "nuance" | "challenge"
        post_context:      Brief description of the post for context.
        cultural_register: Country-level communication profile.
                           If None, loaded from the replier's country.

    Returns:
        Prompt string.
    """
    reg = cultural_register or load_register(getattr(replier, "country", "default") or "default")

    stance_instructions = {
        "agree": (
            "You agree. Express agreement and add your own angle or personal experience — "
            "don't just say 'agree', add something new."
        ),
        "amplify": (
            "You strongly agree. Add a sharper or more specific version of what they said."
        ),
        "nuance": (
            "You partially agree but want to add a dimension they missed. "
            "Stay respectful but add something real."
        ),
        "challenge": (
            "You see it differently. Push back subtly on the framing — "
            "avoid direct confrontation with power or authority (socially unsafe). "
            "Reframe, redirect, or question the premise. Brief and measured."
        ),
    }

    country_name = replier.country.upper() if hasattr(replier, "country") and replier.country else "Egypt"
    demo = (
        f"You are a {replier.age} {replier.gender} in {replier.residence} {country_name}. "
        f"Education: {replier.education}. Wealth: {replier.wealth_tier}."
    )
    author_desc = (
        f"{original_author.age} {original_author.gender}, "
        f"{original_author.residence}, {original_author.wealth_tier} income"
    )

    cultural_block = _build_cultural_context(reg)

    return (
        f"{demo}\n\n"
        f"[Cultural context]\n{cultural_block}\n\n"
        f"Context: {post_context}\n\n"
        f"You are replying to this comment (written by a {author_desc}):\n"
        f"\"{original_comment}\"\n\n"
        f"Your reply stance: {stance_instructions.get(stance, stance)}\n\n"
        "Write your reply now. 1-2 sentences max. Just the reply text, nothing else."
    )
