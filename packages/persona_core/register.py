# SPDX-License-Identifier: AGPL-3.0-or-later
"""
CulturalRegister — per-country online communication profile.

Each register has two kinds of fields:

  Qualitative  — set by a researcher with domain knowledge of that country's
                 online culture.  Updated infrequently.

  Quantitative — calibrated from real engagement data by the calibration
                 pipeline (packages/calibration).  Overwritten when fresh
                 data is available.

Registers are stored as JSON files in packages/persona_core/registers/.
Unknown countries fall back to 'default'.

Usage:
    from packages.persona_core.register import load_register
    reg = load_register("eg")
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Optional

_REGISTERS_DIR = pathlib.Path(__file__).parent / "registers"


@dataclass
class CulturalRegister:
    """
    Country-level online communication profile used to ground persona
    comment and reply generation.

    All fields have defaults so partial JSON files are valid — missing
    fields fall through to the default register values.
    """

    country: str = "default"

    # ── Qualitative: humor ────────────────────────────────────────────────────
    humor_style: str = "warm"
    """
    One of:
      "absurdist_escalation"  — complaint taken to ridiculous extremes (Egypt)
      "dry"                   — understatement, deadpan
      "sarcastic"             — irony, mockery
      "warm"                  — jokes with affection, not edge
      "formal"                — minimal humor, dignified register
    """

    humor_frequency: float = 0.3
    """
    0.0 = almost never humorous
    1.0 = almost every comment has a humorous element
    """

    # ── Qualitative: formality ────────────────────────────────────────────────
    formality: str = "informal"
    """
    "very_informal" | "informal" | "mixed" | "formal"
    Controls whether the LLM uses dialect, slang, casual punctuation.
    """

    dialect_note: str = ""
    """
    Free-text note for the LLM about the specific dialect/register to use.
    E.g. "Egyptian colloquial Arabic (عامية مصرية)" or "Moroccan Darija mixed with French"
    """

    # ── Qualitative: code-switching ───────────────────────────────────────────
    code_switch_languages: list[str] = field(default_factory=list)
    """ISO 639-1 codes of languages that naturally appear alongside the primary language."""

    code_switch_rate: float = 0.2
    """
    0.0 = never code-switches
    1.0 = heavily mixed (e.g. Francophones in Morocco)
    """

    code_switch_note: str = ""
    """
    Free-text guidance for the LLM on HOW code-switching manifests.
    E.g. "English words for tech, brands, and youth slang"
    """

    # ── Qualitative: comment style ────────────────────────────────────────────
    typical_comment_length: str = "short"
    """
    "very_short"  (emoji / 2-3 words)
    "short"       (1 sentence)
    "medium"      (2-3 sentences)
    "long"        (paragraph)
    """

    direct_address_style: str = ""
    """
    How commenters typically address the post author or each other.
    E.g. "يسطا / يعم / ياعم" for Egypt, "khoya / sah" for Morocco.
    Leave blank if not applicable.
    """

    collective_framing: bool = False
    """
    True if commenters typically use collective "we" framing (إحنا / نحن)
    rather than individual "I" (أنا / أنا شخصياً).
    Egypt = True, Gulf = False.
    """

    political_directness: float = 0.3
    """
    0.0 = very cautious (self-censorship common)
    1.0 = very direct (no fear of political expression)
    """

    emotional_expressiveness: float = 0.6
    """
    0.0 = stoic, restrained
    1.0 = highly expressive (exclamation marks, emotional openers)
    """

    # ── Qualitative: opening phrases ─────────────────────────────────────────
    avoid_openers: list[str] = field(default_factory=list)
    """
    Words/phrases that are overused and should be avoided as comment openers.
    The calibration pipeline can populate this from real comment analysis.
    """

    preferred_openers: list[str] = field(default_factory=list)
    """
    Natural comment opening patterns for this country/culture.
    Used to vary comment starts away from generic LLM defaults.
    """

    # ── Quantitative: engagement rates (calibration pipeline writes these) ────
    react_rate: float = 0.40
    """Fraction of exposed personas that react at all."""

    comment_rate: float = 0.12
    """Fraction of exposed personas that leave a comment."""

    reply_rate: float = 0.40
    """Fraction of comments that receive at least one reply."""

    emoji_weights: dict[str, float] = field(default_factory=lambda: {
        "like":  0.20,
        "love":  0.25,
        "haha":  0.10,
        "wow":   0.15,
        "sad":   0.20,
        "angry": 0.10,
    })
    """
    Relative weights for emoji selection.
    Calibration pipeline replaces these with empirically measured values.
    """

    humor_notes: list[str] = field(default_factory=list)
    """Free-text humor style notes injected into the cultural context block."""

    high_humor_persona_rate: float = 0.15
    """Fraction of personas that use heightened (Henedy-style) humor. Egypt: 0.25."""

    # ── Social graph parameters (research-grounded per country) ──────────────
    avg_following: int = 180
    """
    Average number of accounts a persona follows.
    Derived from Arab Social Media Report + Hofstede collectivism scores.
    Egypt: 420, Saudi: 370, Morocco: 310, UAE: 290, default: 180.
    """

    follow_homophily: float = 0.50
    """
    Strength of homophily clustering (0–1).
    Higher = edges concentrate among demographically similar personas.
    Egypt: 0.68 (dense collectivist), Saudi: 0.74, Morocco: 0.62, UAE: 0.55.
    """

    # ── Metadata ──────────────────────────────────────────────────────────────
    calibrated: bool = False
    """True once the quantitative fields have been set by the calibration pipeline."""

    calibration_source: Optional[str] = None
    """Description of the data source used for calibration."""

    schema_version: str = "1.0"


def load_register(country: str) -> CulturalRegister:
    """
    Load a CulturalRegister for the given ISO country code.

    Falls back to 'default' if no country-specific register exists.
    Merges country register on top of default so missing fields always
    have a valid value.
    """
    default = _load_json("default")
    if country != "default":
        country_data = _load_json(country)
        # Merge: country values override default values
        merged = {**default, **country_data, "country": country}
    else:
        merged = {**default, "country": "default"}

    # Filter to known fields only (forward-compat: ignore unknown keys)
    known = {f.name for f in CulturalRegister.__dataclass_fields__.values()}
    merged = {k: v for k, v in merged.items() if k in known}
    return CulturalRegister(**merged)


def save_register(reg: CulturalRegister) -> None:
    """Persist a CulturalRegister back to its JSON file."""
    _REGISTERS_DIR.mkdir(exist_ok=True)
    path = _REGISTERS_DIR / f"{reg.country}.json"
    data = asdict(reg)
    data.pop("country")   # stored in filename, not in content
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_json(country: str) -> dict:
    path = _REGISTERS_DIR / f"{country}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)
