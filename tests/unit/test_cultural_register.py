# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for CulturalRegister loading, merging, and prompt injection."""
import pytest

from packages.persona_core.register import CulturalRegister, load_register, save_register
from packages.persona_core.schema import PersonaProfile
from packages.persona_core.voice import build_comment_prompt, build_reply_prompt, _build_cultural_context


# ── load_register ─────────────────────────────────────────────────────────────

def test_load_default_register():
    reg = load_register("default")
    assert reg.country == "default"
    assert isinstance(reg.emoji_weights, dict)
    assert set(reg.emoji_weights.keys()) == {"like", "love", "haha", "wow", "sad", "angry"}


def test_load_egypt_register():
    reg = load_register("eg")
    assert reg.country == "eg"
    assert reg.humor_style == "absurdist_escalation"
    assert reg.humor_frequency >= 0.5
    assert reg.formality == "very_informal"
    assert "en" in reg.code_switch_languages
    assert reg.collective_framing is True


def test_unknown_country_falls_back_to_default():
    reg = load_register("zz")   # nonexistent
    assert reg.country == "zz"
    # Should have default values for quantitative fields
    assert reg.react_rate == pytest.approx(0.40, abs=0.05)


def test_egypt_overrides_default_humor_frequency():
    default = load_register("default")
    egypt   = load_register("eg")
    assert egypt.humor_frequency > default.humor_frequency


def test_egypt_emoji_weights_sum_to_one():
    reg = load_register("eg")
    total = sum(reg.emoji_weights.values())
    assert abs(total - 1.0) < 0.01


def test_default_emoji_weights_sum_to_one():
    reg = load_register("default")
    total = sum(reg.emoji_weights.values())
    assert abs(total - 1.0) < 0.01


def test_egypt_haha_higher_than_default():
    """Egypt's humor frequency should push haha weight above default."""
    default = load_register("default")
    egypt   = load_register("eg")
    assert egypt.emoji_weights["haha"] > default.emoji_weights["haha"]


def test_register_has_avoid_openers():
    reg = load_register("eg")
    assert isinstance(reg.avoid_openers, list)
    assert len(reg.avoid_openers) > 0


def test_register_has_preferred_openers():
    reg = load_register("eg")
    assert isinstance(reg.preferred_openers, list)
    assert len(reg.preferred_openers) > 0


# ── _build_cultural_context ───────────────────────────────────────────────────

def test_cultural_context_contains_dialect():
    reg = load_register("eg")
    ctx = _build_cultural_context(reg)
    assert "عامية مصرية" in ctx or "Egyptian" in ctx


def test_cultural_context_contains_humor_for_high_frequency():
    reg = load_register("eg")
    ctx = _build_cultural_context(reg)
    assert "humor" in ctx.lower() or "Humor" in ctx


def test_cultural_context_contains_avoid_openers():
    reg = load_register("eg")
    ctx = _build_cultural_context(reg)
    assert "NOT" in ctx or "not" in ctx  # avoid_openers instruction


def test_cultural_context_contains_preferred_openers():
    reg = load_register("eg")
    ctx = _build_cultural_context(reg)
    # At least one preferred opener should appear
    assert any(opener in ctx for opener in reg.preferred_openers[:3])


def test_cultural_context_no_humor_block_when_low_frequency():
    reg = CulturalRegister(country="test", humor_frequency=0.1, humor_style="dry")
    ctx = _build_cultural_context(reg)
    # Low frequency — no humor line at all
    assert "humor" not in ctx.lower()


# ── build_comment_prompt ──────────────────────────────────────────────────────

_PERSONA = PersonaProfile(
    id=1, seed=42, age="18-34", gender="female",
    residence="urban", education="secondary",
    wealth_tier="lower_middle", country="eg",
)


def test_comment_prompt_contains_cultural_context():
    reg    = load_register("eg")
    prompt = build_comment_prompt(_PERSONA, "أسعار الوقود زادت!", cultural_register=reg)
    assert "[Cultural context]" in prompt


def test_comment_prompt_contains_post_text():
    reg    = load_register("eg")
    prompt = build_comment_prompt(_PERSONA, "أسعار الوقود زادت!", cultural_register=reg)
    assert "أسعار الوقود زادت!" in prompt


def test_comment_prompt_contains_image_description():
    reg    = load_register("eg")
    prompt = build_comment_prompt(
        _PERSONA, "صورة جميلة",
        image_description="A sunset over the Nile",
        cultural_register=reg,
    )
    assert "A sunset over the Nile" in prompt


def test_comment_prompt_loads_register_from_country_if_not_provided():
    # No cultural_register passed — should load from persona.country = "eg"
    prompt = build_comment_prompt(_PERSONA, "test post")
    assert "[Cultural context]" in prompt
    assert "عامية مصرية" in prompt or "Egyptian" in prompt


def test_comment_prompt_avoid_openers_present():
    reg    = load_register("eg")
    prompt = build_comment_prompt(_PERSONA, "test", cultural_register=reg)
    # At least one avoided opener listed
    assert any(opener in prompt for opener in reg.avoid_openers[:2])


# ── build_reply_prompt ────────────────────────────────────────────────────────

_AUTHOR = PersonaProfile(
    id=2, seed=7, age="35-54", gender="male",
    residence="rural", education="primary",
    wealth_tier="low", country="eg",
)


def test_reply_prompt_contains_cultural_context():
    reg    = load_register("eg")
    prompt = build_reply_prompt(
        replier=_PERSONA,
        original_comment="ده بقى كتير أوي!",
        original_author=_AUTHOR,
        stance="agree",
        post_context="أسعار الوقود",
        cultural_register=reg,
    )
    assert "[Cultural context]" in prompt


def test_reply_prompt_contains_original_comment():
    reg    = load_register("eg")
    prompt = build_reply_prompt(
        replier=_PERSONA,
        original_comment="ده بقى كتير أوي!",
        original_author=_AUTHOR,
        stance="challenge",
        post_context="أسعار الوقود",
        cultural_register=reg,
    )
    assert "ده بقى كتير أوي!" in prompt


def test_reply_prompt_stance_agree_in_prompt():
    reg    = load_register("eg")
    prompt = build_reply_prompt(
        replier=_PERSONA,
        original_comment="تعليق",
        original_author=_AUTHOR,
        stance="agree",
        post_context="context",
        cultural_register=reg,
    )
    assert "agree" in prompt.lower()


def test_reply_prompt_loads_register_from_country_if_not_provided():
    prompt = build_reply_prompt(
        replier=_PERSONA,
        original_comment="test",
        original_author=_AUTHOR,
        stance="nuance",
        post_context="context",
    )
    assert "[Cultural context]" in prompt


# ── save_register roundtrip ───────────────────────────────────────────────────

def test_save_and_reload_register(tmp_path, monkeypatch):
    """save_register writes JSON; load_register reads it back correctly."""
    import packages.persona_core.register as reg_module
    monkeypatch.setattr(reg_module, "_REGISTERS_DIR", tmp_path)

    reg = CulturalRegister(
        country="tz",
        humor_style="warm",
        humor_frequency=0.4,
        react_rate=0.35,
        calibrated=True,
        calibration_source="test",
    )
    save_register(reg)

    loaded = load_register("tz")
    assert loaded.humor_style == "warm"
    assert loaded.humor_frequency == pytest.approx(0.4)
    assert loaded.react_rate == pytest.approx(0.35)
    assert loaded.calibrated is True
