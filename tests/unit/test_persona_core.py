# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for packages/persona_core — no LLM calls."""
import random
import pytest

# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
from packages.persona_core.schema import PersonaProfile, FacebookProfile


class TestPersonaProfile:
    def _make(self, **kwargs) -> PersonaProfile:
        defaults = dict(
            id=0, seed=42,
            age="18-34", gender="male", residence="urban",
            education="secondary", wealth_tier="lower_middle",
        )
        defaults.update(kwargs)
        return PersonaProfile(**defaults)

    def test_defaults(self):
        p = self._make()
        assert p.country == "eg"
        assert p.city is None
        assert p.occupation is None

    def test_as_dict_keys(self):
        p = self._make()
        d = p.as_dict()
        for key in ("id", "seed", "age", "gender", "residence", "education", "wealth_tier", "country"):
            assert key in d

    def test_as_dict_values(self):
        p = self._make(age="35-54", gender="female", city="Cairo")
        d = p.as_dict()
        assert d["age"] == "35-54"
        assert d["gender"] == "female"
        assert d["city"] == "Cairo"

    @pytest.mark.parametrize("age,expected", [
        ("18-34", "18_34"),
        ("35-54", "35_54"),
        ("55+",   "55plus"),
    ])
    def test_segment_key_age_mapping(self, age, expected):
        p = self._make(age=age, residence="urban", wealth_tier="high", gender="female")
        assert p.segment_key() == f"urban_{expected}_high_female"

    def test_segment_key_format(self):
        p = self._make(residence="rural", age="18-34", wealth_tier="low", gender="male")
        assert p.segment_key() == "rural_18_34_low_male"

    def test_segment_key_unknown_age_falls_back(self):
        p = self._make(age="unknown")
        # Should not raise; falls back to 35_54
        key = p.segment_key()
        assert "35_54" in key


class TestFacebookProfile:
    def _make(self, full_name_ar="نور محمد", **kwargs) -> FacebookProfile:
        defaults = dict(
            full_name_ar=full_name_ar,
            full_name_en="Nour Mohamed",
            username="nour.m",
            join_year="2015",
            bio="Bio text",
            avatar_color="#aabbcc",
            cover_gradient=["#111111", "#222222"],
            about={},
            life_events=[],
            recent_posts=[],
            liked_pages=[],
            groups=[],
            friends_sample=[],
        )
        defaults.update(kwargs)
        return FacebookProfile(**defaults)

    def test_initials_two_words(self):
        fp = self._make(full_name_ar="نور محمد")
        assert fp.initials() == "نم"

    def test_initials_one_word(self):
        fp = self._make(full_name_ar="سارة")
        assert fp.initials() == "سا"

    def test_initials_empty(self):
        fp = self._make(full_name_ar="")
        assert fp.initials() == "؟"

    def test_voice_fields_default_empty(self):
        fp = self._make()
        assert fp.backstory == ""
        assert fp.speech_style == ""
        assert fp.recent_life == ""


# ---------------------------------------------------------------------------
# sampler
# ---------------------------------------------------------------------------
from packages.persona_core.sampler import sample_personas, apply_engagement_gate, REACT_RATE, COMMENT_RATE, SHARE_RATE


class TestSamplePersonas:
    def test_count(self):
        assert len(sample_personas(10, seed=42)) == 10

    def test_returns_persona_profiles(self):
        from packages.persona_core.schema import PersonaProfile
        ps = sample_personas(3, seed=1)
        for p in ps:
            assert isinstance(p, PersonaProfile)

    def test_ids_sequential(self):
        ps = sample_personas(5, seed=42)
        assert [p.id for p in ps] == [0, 1, 2, 3, 4]

    def test_seeds_offset(self):
        ps = sample_personas(3, seed=10)
        assert ps[0].seed == 10
        assert ps[1].seed == 11
        assert ps[2].seed == 12

    def test_reproducible(self):
        a = [p.as_dict() for p in sample_personas(20, seed=7)]
        b = [p.as_dict() for p in sample_personas(20, seed=7)]
        assert a == b

    def test_different_seeds_differ(self):
        a = [p.age for p in sample_personas(20, seed=1)]
        b = [p.age for p in sample_personas(20, seed=2)]
        assert a != b

    def test_valid_age_values(self):
        for p in sample_personas(50, seed=0):
            assert p.age in ("18-34", "35-54", "55+")

    def test_valid_gender_values(self):
        for p in sample_personas(50, seed=0):
            assert p.gender in ("male", "female")

    def test_valid_residence_values(self):
        for p in sample_personas(50, seed=0):
            assert p.residence in ("urban", "rural")

    def test_valid_education_values(self):
        for p in sample_personas(50, seed=0):
            assert p.education in ("none", "primary", "secondary", "tertiary")

    def test_valid_wealth_tier_values(self):
        for p in sample_personas(50, seed=0):
            assert p.wealth_tier in ("low", "lower_middle", "upper_middle", "high")

    def test_country_default(self):
        ps = sample_personas(5, seed=0)
        assert all(p.country == "eg" for p in ps)

    def test_country_override(self):
        ps = sample_personas(5, country="eg", seed=0)
        assert all(p.country == "eg" for p in ps)


class TestApplyEngagementGate:
    def _gated(self, n=100, seed=42):
        return apply_engagement_gate(sample_personas(n, seed=seed), seed=seed)

    def test_returns_dicts_with_gate_fields(self):
        result = self._gated(10)
        for d in result:
            assert "will_react" in d
            assert "will_comment" in d
            assert "will_share" in d

    def test_preserves_persona_fields(self):
        result = self._gated(5)
        for d in result:
            assert "age" in d
            assert "gender" in d
            assert "wealth_tier" in d

    def test_comment_implies_react(self):
        result = self._gated(500)
        for d in result:
            if d["will_comment"]:
                assert d["will_react"]

    def test_share_implies_react(self):
        result = self._gated(500)
        for d in result:
            if d["will_share"]:
                assert d["will_react"]

    def test_approximate_react_rate(self):
        result = self._gated(2000)
        rate = sum(1 for d in result if d["will_react"]) / len(result)
        assert abs(rate - REACT_RATE) < 0.05

    def test_approximate_comment_rate(self):
        result = self._gated(2000)
        rate = sum(1 for d in result if d["will_comment"]) / len(result)
        assert abs(rate - COMMENT_RATE) < 0.05

    def test_approximate_share_rate(self):
        result = self._gated(2000)
        rate = sum(1 for d in result if d["will_share"]) / len(result)
        assert abs(rate - SHARE_RATE) < 0.03

    def test_reproducible(self):
        a = self._gated(50, seed=7)
        b = self._gated(50, seed=7)
        assert [d["will_react"] for d in a] == [d["will_react"] for d in b]

    def test_different_seeds_differ(self):
        a = [d["will_react"] for d in self._gated(50, seed=1)]
        b = [d["will_react"] for d in self._gated(50, seed=2)]
        assert a != b

    def test_custom_rates(self):
        result = apply_engagement_gate(sample_personas(1000, seed=0), seed=0, react_rate=1.0, comment_rate=1.0)
        assert all(d["will_react"] for d in result)
        assert all(d["will_comment"] for d in result)


# ---------------------------------------------------------------------------
# social
# ---------------------------------------------------------------------------
from packages.persona_core.social import social_distance, reply_stance


def _p(wealth="lower_middle", age="18-34", education="secondary", residence="urban", gender="male") -> dict:
    return {"wealth_tier": wealth, "age": age, "education": education, "residence": residence, "gender": gender}


class TestSocialDistance:
    def test_identical_is_zero(self):
        p = _p()
        assert social_distance(p, p) == 0.0

    def test_symmetric(self):
        a = _p(wealth="low", age="18-34")
        b = _p(wealth="high", age="55+")
        assert social_distance(a, b) == social_distance(b, a)

    def test_wealth_dominates(self):
        # Maximum wealth distance (low vs high = 3 steps × 2.0 = 6.0)
        a = _p(wealth="low")
        b = _p(wealth="high")
        assert social_distance(a, b) == 6.0

    def test_residence_contributes(self):
        a = _p(residence="urban")
        b = _p(residence="rural")
        assert social_distance(a, b) == 0.5

    def test_gender_contributes(self):
        # g = 0.5 when genders differ, weight = 0.25 → contribution = 0.5 * 0.25 = 0.125
        a = _p(gender="male")
        b = _p(gender="female")
        assert social_distance(a, b) == 0.125

    def test_non_negative(self):
        import itertools
        wealths = ["low", "lower_middle", "upper_middle", "high"]
        ages    = ["18-34", "35-54", "55+"]
        for w1, w2 in itertools.product(wealths, repeat=2):
            for a1, a2 in itertools.product(ages, repeat=2):
                assert social_distance(_p(wealth=w1, age=a1), _p(wealth=w2, age=a2)) >= 0

    def test_education_contributes(self):
        a = _p(education="none")
        b = _p(education="tertiary")  # 3 steps × 0.5 = 1.5
        assert social_distance(a, b) == 1.5


class TestReplyStance:
    def test_valid_stances(self):
        rng = random.Random(0)
        valid = {"agree", "amplify", "nuance", "challenge"}
        for dist in [0.0, 1.0, 2.0, 3.0, 5.0]:
            for _ in range(10):
                assert reply_stance(dist, rng) in valid

    def test_close_distance_no_challenge(self):
        """At distance 0, challenge is impossible (weight 0)."""
        rng = random.Random(42)
        stances = {reply_stance(0.0, rng) for _ in range(50)}
        assert "challenge" not in stances

    def test_high_distance_no_amplify(self):
        """At distance > 3, amplify is impossible (weight 0)."""
        rng = random.Random(42)
        stances = {reply_stance(5.0, rng) for _ in range(50)}
        assert "amplify" not in stances

    def test_close_distance_prefers_agree_amplify(self):
        rng = random.Random(0)
        counts = {"agree": 0, "amplify": 0, "nuance": 0, "challenge": 0}
        for _ in range(200):
            counts[reply_stance(0.5, rng)] += 1
        assert counts["agree"] + counts["amplify"] > counts["nuance"]

    def test_high_distance_prefers_nuance(self):
        rng = random.Random(0)
        counts = {"agree": 0, "amplify": 0, "nuance": 0, "challenge": 0}
        for _ in range(200):
            counts[reply_stance(4.0, rng)] += 1
        assert counts["nuance"] > counts["agree"]


# ---------------------------------------------------------------------------
# voice
# ---------------------------------------------------------------------------
from packages.persona_core.voice import build_system_prompt, build_comment_prompt, build_reply_prompt
from packages.persona_core.schema import PersonaProfile, FacebookProfile


def _persona(**kwargs) -> PersonaProfile:
    defaults = dict(
        id=0, seed=1, age="18-34", gender="male", residence="urban",
        education="secondary", wealth_tier="lower_middle",
    )
    defaults.update(kwargs)
    return PersonaProfile(**defaults)


def _facebook_profile(**kwargs) -> FacebookProfile:
    defaults = dict(
        full_name_ar="أحمد سامي", full_name_en="Ahmed Sami",
        username="ahmed.sami", join_year="2016",
        bio="مرحبا", avatar_color="#123456",
        cover_gradient=["#aaa", "#bbb"],
        about={"current_city": "Cairo", "work": "Engineer"},
        life_events=[], recent_posts=[], liked_pages=[],
        groups=[], friends_sample=[],
        backstory="Ahmed is a young engineer.",
        speech_style="Writes in Egyptian colloquial Arabic with English terms.",
        recent_life="Thinking about his next project.",
    )
    defaults.update(kwargs)
    return FacebookProfile(**defaults)


class TestBuildSystemPrompt:
    def test_contains_persona_name_when_no_profile(self):
        p = _persona(age="35-54", gender="female")
        prompt = build_system_prompt(p)
        assert "female" in prompt
        assert "35-54" in prompt

    def test_uses_facebook_profile_name(self):
        fp = _facebook_profile()
        prompt = build_system_prompt(_persona(), facebook_profile=fp)
        assert "أحمد سامي" in prompt
        assert "Ahmed Sami" in prompt

    def test_contains_backstory(self):
        fp = _facebook_profile()
        prompt = build_system_prompt(_persona(), facebook_profile=fp)
        assert fp.backstory in prompt

    def test_contains_speech_style(self):
        fp = _facebook_profile()
        prompt = build_system_prompt(_persona(), facebook_profile=fp)
        assert fp.speech_style in prompt

    def test_contains_recent_life(self):
        fp = _facebook_profile()
        prompt = build_system_prompt(_persona(), facebook_profile=fp)
        assert fp.recent_life in prompt

    def test_platform_context_messenger(self):
        prompt = build_system_prompt(_persona(), platform="facebook_messenger")
        assert "Messenger" in prompt

    def test_platform_context_post(self):
        prompt = build_system_prompt(_persona(), platform="facebook_post")
        assert "post" in prompt.lower()

    def test_never_break_character_rule(self):
        prompt = build_system_prompt(_persona())
        assert "Never break character" in prompt or "never break character" in prompt.lower()

    def test_education_none_speech_style(self):
        p = _persona(education="none")
        prompt = build_system_prompt(p)
        assert "عامية مصرية" in prompt

    def test_education_tertiary_code_switching(self):
        p = _persona(education="tertiary")
        prompt = build_system_prompt(p)
        assert "English" in prompt


class TestBuildCommentPrompt:
    def test_contains_post_text(self):
        p = _persona()
        prompt = build_comment_prompt(p, "Some post text here")
        assert "Some post text here" in prompt

    def test_contains_image_description(self):
        p = _persona()
        prompt = build_comment_prompt(p, "Post", image_description="Photo of a bridge")
        assert "Photo of a bridge" in prompt

    def test_no_image_when_none(self):
        p = _persona()
        prompt = build_comment_prompt(p, "Post", image_description=None)
        assert "Image:" not in prompt

    def test_angle_deterministic_from_seed(self):
        p = _persona(seed=99)
        prompt1 = build_comment_prompt(p, "Post")
        prompt2 = build_comment_prompt(p, "Post")
        assert prompt1 == prompt2

    def test_angle_varies_by_seed(self):
        prompts = {build_comment_prompt(_persona(seed=i), "Post") for i in range(10)}
        # At least some variation across 10 seeds
        assert len(prompts) > 1

    def test_explicit_angle_index(self):
        p = _persona(seed=0)
        p2 = _persona(seed=99)
        # Same angle_index → same angle regardless of seed
        prompt_a = build_comment_prompt(p,  "Post", angle_index=0)
        prompt_b = build_comment_prompt(p2, "Post", angle_index=0)
        # Both should contain the same angle text
        from packages.persona_core.voice import _COMMENT_ANGLES
        assert _COMMENT_ANGLES[0] in prompt_a
        assert _COMMENT_ANGLES[0] in prompt_b

    def test_contains_arabic_instruction(self):
        prompt = build_comment_prompt(_persona(), "Post")
        assert "عامية مصرية" in prompt

    def test_all_ten_angles_reachable(self):
        from packages.persona_core.voice import _COMMENT_ANGLES
        assert len(_COMMENT_ANGLES) == 10
        for i, angle in enumerate(_COMMENT_ANGLES):
            prompt = build_comment_prompt(_persona(), "Post", angle_index=i)
            assert angle in prompt


class TestBuildReplyPrompt:
    def _call(self, stance="agree"):
        replier = _persona(seed=1, age="18-34", wealth_tier="lower_middle")
        author  = _persona(seed=2, age="35-54", wealth_tier="upper_middle")
        return build_reply_prompt(
            replier=replier,
            original_comment="الأسعار ارتفعت جداً",
            original_author=author,
            stance=stance,
            post_context="Fuel subsidy cuts announced",
        )

    def test_contains_original_comment(self):
        assert "الأسعار ارتفعت جداً" in self._call()

    def test_contains_post_context(self):
        assert "Fuel subsidy cuts" in self._call()

    def test_contains_arabic_instruction(self):
        assert "عامية مصرية" in self._call()

    @pytest.mark.parametrize("stance", ["agree", "amplify", "nuance", "challenge"])
    def test_all_stances_produce_output(self, stance):
        prompt = self._call(stance=stance)
        assert len(prompt) > 50

    def test_challenge_stance_safety_note(self):
        prompt = self._call(stance="challenge")
        # Should include guidance not to make it socially unsafe
        assert "NOT" in prompt or "not" in prompt.lower()


# ---------------------------------------------------------------------------
# profiler — no LLM calls; test only pure helpers
# ---------------------------------------------------------------------------
from packages.persona_core.profiler import _parse_response, _dict_to_facebook_profile, _cache_path


class TestParseResponse:
    def _minimal(self):
        return {
            "full_name_ar": "نور", "full_name_en": "Nour", "username": "nour",
            "join_year": 2015, "bio": "bio", "avatar_color": "#fff",
            "cover_gradient": ["#111", "#222"],
            "about": {}, "life_events": [], "recent_posts": [],
            "liked_pages": [], "groups": [], "friends_sample": [],
            "backstory": "", "speech_style": "", "recent_life": "",
        }

    def test_plain_json(self):
        import json
        raw = json.dumps(self._minimal())
        result = _parse_response(raw)
        assert result["full_name_en"] == "Nour"

    def test_strips_markdown_fence(self):
        import json
        raw = "```json\n" + json.dumps(self._minimal()) + "\n```"
        result = _parse_response(raw)
        assert result["username"] == "nour"

    def test_strips_plain_fence(self):
        import json
        raw = "```\n" + json.dumps(self._minimal()) + "\n```"
        result = _parse_response(raw)
        assert result["bio"] == "bio"

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            _parse_response("not json at all {")


class TestDictToFacebookProfile:
    def _minimal(self):
        return {
            "full_name_ar": "نور", "full_name_en": "Nour", "username": "nour",
            "join_year": 2015, "bio": "bio", "avatar_color": "#fff",
            "cover_gradient": ["#111", "#222"],
            "about": {"work": "teacher"}, "life_events": [{"year": 2010, "event": "x", "emoji": "🎓"}],
            "recent_posts": [], "liked_pages": [], "groups": [], "friends_sample": [],
            "backstory": "Rich backstory", "speech_style": "Informal", "recent_life": "Busy",
        }

    def test_returns_facebook_profile(self):
        from packages.persona_core.schema import FacebookProfile
        fp = _dict_to_facebook_profile(self._minimal())
        assert isinstance(fp, FacebookProfile)

    def test_fields_populated(self):
        fp = _dict_to_facebook_profile(self._minimal())
        assert fp.full_name_ar == "نور"
        assert fp.full_name_en == "Nour"
        assert fp.backstory == "Rich backstory"
        assert fp.speech_style == "Informal"
        assert fp.recent_life == "Busy"
        assert fp.about == {"work": "teacher"}

    def test_missing_fields_use_defaults(self):
        fp = _dict_to_facebook_profile({})
        assert fp.full_name_ar == ""
        assert fp.avatar_color == "#1877f2"
        assert fp.cover_gradient == ["#1877f2", "#42b72a"]

    def test_join_year_coerced_to_str(self):
        d = self._minimal()
        d["join_year"] = 2010
        fp = _dict_to_facebook_profile(d)
        assert fp.join_year == "2010"


class TestCachePath:
    def test_returns_path_object(self):
        import pathlib
        p = _persona()
        path = _cache_path(p)
        assert isinstance(path, pathlib.Path)

    def test_path_contains_country_and_seed(self):
        p = _persona(seed=1234)
        path = _cache_path(p)
        assert "eg" in path.name
        assert "1234" in path.name

    def test_different_personas_different_paths(self):
        p1 = _persona(seed=1)
        p2 = _persona(seed=2)
        assert _cache_path(p1) != _cache_path(p2)

    def test_same_persona_same_path(self):
        p = _persona(seed=99)
        assert _cache_path(p) == _cache_path(p)
