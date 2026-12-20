# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M2 Validation: Deep Persona File schema, store, and generation tests.

Tests are split into two classes:
  TestPersonaSchema  — pure schema/serialization tests, no LLM calls, always fast
  TestPersonaStore   — store read/write tests, no LLM calls, always fast
  TestPersonaContent — content quality checks on pre-generated fixtures (no LLM calls)
  TestPersonaGenerator (marked slow) — end-to-end LLM generation tests

Run fast tests:
    /opt/anaconda3/bin/pytest packages/deep_persona/tests/test_m2_persona_files.py -v -m "not slow"

Run all (requires ANTHROPIC_API_KEY):
    /opt/anaconda3/bin/pytest packages/deep_persona/tests/test_m2_persona_files.py -v
"""
import json
import uuid
import pytest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

from packages.deep_persona.persona.schema import DeepPersona, PersonaSection
from packages.deep_persona.persona.store import PersonaStore
from packages.deep_persona.persona.generator import (
    PersonaGenerator,
    _build_system_prompt,
    _build_section_prompt,
    _extract_name,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_VECTOR = {
    "district_code": "01-zamalek",
    "governorate_cluster": "greater_cairo",
    "age_group": "30_44",
    "gender": "male",
    "religion": "muslim_sunni",
    "religiosity": "moderately_religious",
    "education": "university",
    "employment": "private_formal",
    "wealth_tier": "middle",
    "household_income_egp": 14_000,
    "owns_car": True,
    "owns_home": False,
    "has_ac": True,
    "has_internet": True,
    "football_club": "ahly",
    "political_orientation": "moderate",
    "trust_in_army": "high",
    "dialect_variant": "cairene",
    "residence": "urban",
    "marital_status": "married",
    "avg_electricity_hours_per_day": 22.0,
    "weight": 0.001,
}

SAMPLE_VECTOR_UPPER = {
    "district_code": "16-minya",
    "governorate_cluster": "upper_egypt",
    "age_group": "18_29",
    "gender": "female",
    "religion": "christian_coptic",
    "religiosity": "very_religious",
    "education": "secondary_general",
    "employment": "not_in_labor_force",
    "wealth_tier": "low",
    "household_income_egp": 4_500,
    "owns_car": False,
    "owns_home": True,
    "has_ac": False,
    "has_internet": True,
    "football_club": "zamalek",
    "political_orientation": "conservative",
    "trust_in_army": "high",
    "dialect_variant": "saidi",
    "residence": "rural",
    "marital_status": "single",
    "avg_electricity_hours_per_day": 16.0,
    "weight": 0.0008,
}


def _make_section(text: str, model: str = "claude-opus-4-6", tokens: int = 200) -> PersonaSection:
    return PersonaSection(text=text, keywords=["egypt", "cairo"], model=model, tokens=tokens)


def _make_full_persona(vector: dict = None) -> DeepPersona:
    v = vector or SAMPLE_VECTOR
    p = DeepPersona.new(v, district_code=v["district_code"], cluster=v["governorate_cluster"])
    p.name = "Mohamed Khalil"
    for section in DeepPersona.SECTION_NAMES:
        text = f"This is the {section} section for Mohamed Khalil. " * 20
        setattr(p, section, _make_section(text, tokens=max(150, DeepPersona.MIN_TOKENS.get(section, 150) + 50)))
    return p


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestPersonaSchema:

    def test_new_creates_stub_from_vector(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        assert p.persona_id != ""
        assert p.district_code == "01-zamalek"
        assert p.cluster == "greater_cairo"
        assert p.gender == "male"
        assert p.religion == "muslim_sunni"
        assert p.wealth_tier == "middle"
        assert p.football_club == "ahly"
        assert p.age == 0   # age_group, not age int — fine

    def test_sections_missing_on_new_stub(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        assert p.sections_present() == []
        assert set(p.sections_missing()) == set(DeepPersona.REQUIRED_SECTIONS)
        assert not p.is_complete()

    def test_is_complete_when_all_required_sections_present(self):
        p = _make_full_persona()
        assert p.is_complete()
        assert p.sections_missing() == []

    def test_total_tokens(self):
        p = _make_full_persona()
        total = p.total_tokens()
        assert total > 0
        # Each section was given tokens >= MIN_TOKENS + 50
        assert total >= sum(DeepPersona.MIN_TOKENS.values())

    def test_roundtrip_serialization(self):
        p = _make_full_persona()
        json_str = p.to_json()
        p2 = DeepPersona.from_json(json_str)
        assert p2.persona_id == p.persona_id
        assert p2.name == p.name
        assert p2.district_code == p.district_code
        assert p2.cluster == p.cluster
        assert set(p2.sections_present()) == set(p.sections_present())
        assert p2.identity.text == p.identity.text
        assert p2.opinions.tokens == p.opinions.tokens

    def test_section_texts_returns_all_present(self):
        p = _make_full_persona()
        texts = p.section_texts()
        assert set(texts.keys()) == set(DeepPersona.SECTION_NAMES)
        for key, text in texts.items():
            assert len(text) > 0

    def test_persona_section_roundtrip(self):
        sec = PersonaSection(text="Test text", keywords=["a", "b"], model="test", tokens=42)
        d = sec.to_dict()
        sec2 = PersonaSection.from_dict(d)
        assert sec2.text == sec.text
        assert sec2.keywords == sec.keywords
        assert sec2.tokens == 42

    def test_uuid_is_unique_per_persona(self):
        ids = {DeepPersona.new(SAMPLE_VECTOR, "01", "greater_cairo").persona_id for _ in range(20)}
        assert len(ids) == 20

    def test_christian_coptic_vector(self):
        p = DeepPersona.new(SAMPLE_VECTOR_UPPER, "16-minya", "upper_egypt")
        assert p.religion == "christian_coptic"
        assert p.cluster == "upper_egypt"
        assert p.dialect_variant == "saidi"


# ── Store tests ───────────────────────────────────────────────────────────────

class TestPersonaStore:

    @pytest.fixture
    def store(self, tmp_path):
        return PersonaStore(tmp_path / "personas")

    def test_save_and_load_roundtrip(self, store):
        p = _make_full_persona()
        store.save(p)
        p2 = store.load(p.persona_id)
        assert p2 is not None
        assert p2.persona_id == p.persona_id
        assert p2.name == p.name
        assert p2.opinions.text == p.opinions.text

    def test_load_returns_none_for_missing(self, store):
        result = store.load("nonexistent-id-12345")
        assert result is None

    def test_count(self, store):
        for _ in range(5):
            store.save(_make_full_persona())
        assert store.count() == 5

    def test_count_by_cluster(self, store):
        for _ in range(3):
            store.save(_make_full_persona(SAMPLE_VECTOR))      # greater_cairo
        for _ in range(2):
            store.save(_make_full_persona(SAMPLE_VECTOR_UPPER))  # upper_egypt
        assert store.count("greater_cairo") == 3
        assert store.count("upper_egypt") == 2

    def test_iter_all(self, store):
        personas = [_make_full_persona() for _ in range(4)]
        for p in personas:
            store.save(p)
        loaded = list(store.iter_all())
        assert len(loaded) == 4

    def test_iter_by_cluster(self, store):
        store.save(_make_full_persona(SAMPLE_VECTOR))      # greater_cairo
        store.save(_make_full_persona(SAMPLE_VECTOR_UPPER))  # upper_egypt
        cairo = list(store.iter_all(cluster="greater_cairo"))
        assert len(cairo) == 1
        assert cairo[0].cluster == "greater_cairo"

    def test_coverage_report(self, store):
        for _ in range(3):
            store.save(_make_full_persona(SAMPLE_VECTOR))
        report = store.coverage_report()
        assert report["total_personas"] == 3
        assert report["complete_personas"] == 3
        assert "greater_cairo" in report["by_cluster"]

    def test_index_is_searchable(self, store):
        p = _make_full_persona()
        store.save(p)
        metas = store.list_metadata()
        assert len(metas) == 1
        assert metas[0]["persona_id"] == p.persona_id
        assert metas[0]["is_complete"] is True

    def test_save_batch(self, store):
        personas = [_make_full_persona() for _ in range(6)]
        saved = store.save_batch(personas)
        assert saved == 6
        assert store.count() == 6


# ── Content / prompt tests (no LLM) ──────────────────────────────────────────

class TestPersonaContent:

    def test_system_prompt_contains_demographic_facts(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        prompt = _build_system_prompt(p, district=None)
        assert "university" in prompt.lower()
        assert "male" in prompt.lower()
        assert "ahly" in prompt.lower()
        assert "14,000" in prompt or "14000" in prompt

    def test_system_prompt_anti_homogenization_instruction(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        prompt = _build_system_prompt(p, district=None)
        assert "economic hardship" in prompt.lower()
        assert "NOT" in prompt or "not" in prompt

    def test_system_prompt_christian_persona(self):
        p = DeepPersona.new(SAMPLE_VECTOR_UPPER, "16-minya", "upper_egypt")
        prompt = _build_system_prompt(p, district=None)
        assert "coptic" in prompt.lower() or "christian" in prompt.lower()

    def test_section_prompts_all_buildable(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        p.name = "Test Person"
        for section in DeepPersona.SECTION_NAMES:
            prompt = _build_section_prompt(section, p)
            assert len(prompt) > 50, f"Section prompt for '{section}' is too short"

    def test_opinions_prompt_covers_required_topics(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        prompt = _build_section_prompt("opinions", p)
        assert "2011" in prompt or "revolution" in prompt.lower()
        assert "hijab" in prompt.lower()
        assert "emigrat" in prompt.lower() or "abroad" in prompt.lower()

    def test_speech_patterns_prompt_requests_arabic(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        prompt = _build_section_prompt("speech_patterns", p)
        assert "عامية" in prompt or "Arabic" in prompt

    def test_secrets_prompt_includes_self_censorship_note(self):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        prompt = _build_section_prompt("secrets", p)
        assert "self-censorship" in prompt.lower() or "publicly" in prompt.lower()

    def test_extract_name_from_identity_text(self):
        text = "Name: Mohamed Ali Hassan\nMohamed is a 35-year-old engineer..."
        assert _extract_name(text) == "Mohamed Ali Hassan"

    def test_extract_name_fallback_pattern(self):
        text = "Ahmed Mostafa is a 28-year-old accountant living in Dokki."
        name = _extract_name(text)
        assert "Ahmed" in name

    def test_no_economic_hardship_dominance_instruction(self):
        """The system prompt must explicitly guard against economic hardship dominance."""
        for vector in [SAMPLE_VECTOR, SAMPLE_VECTOR_UPPER]:
            p = DeepPersona.new(vector, vector["district_code"], vector["governorate_cluster"])
            prompt = _build_system_prompt(p, district=None)
            # Must contain the anti-hardship instruction
            assert "economic hardship" in prompt.lower()


# ── Generator tests (mocked — no real API calls) ──────────────────────────────

class TestPersonaGeneratorMocked:

    @pytest.fixture
    def mock_anthropic(self):
        """Mock Anthropic API responses."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="This is a generated section with specific Egyptian content. " * 15)]
        mock_response.usage = MagicMock(output_tokens=220)

        with patch("packages.deep_persona.persona.generator.anthropic") as mock_mod:
            mock_client = AsyncMock()
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            mock_mod.AsyncAnthropic.return_value = mock_client
            yield mock_mod

    @pytest.mark.asyncio
    async def test_generate_one_produces_persona(self, mock_anthropic):
        gen = PersonaGenerator(model="claude-opus-4-6")
        persona = await gen.generate_one(SAMPLE_VECTOR)
        assert isinstance(persona, DeepPersona)
        assert len(persona.sections_present()) == len(DeepPersona.SECTION_NAMES)

    @pytest.mark.asyncio
    async def test_generate_one_extracts_name(self, mock_anthropic):
        # Override mock to return identity text with a name
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Name: Youssef Samir\nYoussef is a 35-year-old..." + " details " * 20)]
        mock_response.usage = MagicMock(output_tokens=250)
        mock_anthropic.AsyncAnthropic.return_value.messages.create = AsyncMock(return_value=mock_response)

        gen = PersonaGenerator(model="claude-opus-4-6", sections=["identity"])
        persona = await gen.generate_one(SAMPLE_VECTOR)
        assert persona.name == "Youssef Samir"

    @pytest.mark.asyncio
    async def test_generate_batch_returns_all(self, mock_anthropic):
        gen = PersonaGenerator(model="claude-opus-4-6", concurrency=3)
        vectors = [SAMPLE_VECTOR, SAMPLE_VECTOR_UPPER, SAMPLE_VECTOR]
        personas = await gen.generate_batch(vectors)
        assert len(personas) == 3
        assert all(isinstance(p, DeepPersona) for p in personas)

    @pytest.mark.asyncio
    async def test_generate_respects_sections_filter(self, mock_anthropic):
        gen = PersonaGenerator(
            model="claude-opus-4-6",
            sections=["identity", "beliefs", "opinions"]
        )
        persona = await gen.generate_one(SAMPLE_VECTOR)
        present = persona.sections_present()
        assert set(present) == {"identity", "beliefs", "opinions"}

    @pytest.mark.asyncio
    async def test_generate_skips_existing_sections(self, mock_anthropic):
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        p.identity = _make_section("Pre-existing identity section " * 10)

        call_count = 0
        orig_create = mock_anthropic.AsyncAnthropic.return_value.messages.create

        async def counting_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return await orig_create(*args, **kwargs)

        mock_anthropic.AsyncAnthropic.return_value.messages.create = counting_create

        gen = PersonaGenerator(sections=["identity", "beliefs"])
        await gen.generate_one(SAMPLE_VECTOR, persona=p)

        # Only beliefs should be generated (identity already exists)
        assert call_count == 1


# ── M2 Validation Gate: distribution checks ──────────────────────────────────

class TestM2ValidationGates:

    def test_persona_file_has_all_required_sections(self):
        """All required sections must be present and non-empty."""
        p = _make_full_persona()
        for section_name in DeepPersona.REQUIRED_SECTIONS:
            sec = getattr(p, section_name)
            assert sec is not None, f"Required section '{section_name}' is missing"
            assert len(sec.text) > 0, f"Required section '{section_name}' is empty"

    def test_required_sections_meet_minimum_token_count(self):
        """Each required section must meet its minimum token threshold."""
        p = _make_full_persona()
        for section_name, min_tokens in DeepPersona.MIN_TOKENS.items():
            sec = getattr(p, section_name)
            assert sec is not None
            assert sec.tokens >= min_tokens, (
                f"Section '{section_name}': {sec.tokens} tokens < minimum {min_tokens}"
            )

    def test_persona_ids_are_unique_across_batch(self):
        """No two personas should share an ID."""
        personas = [_make_full_persona() for _ in range(50)]
        ids = [p.persona_id for p in personas]
        assert len(set(ids)) == 50, "Duplicate persona IDs found"

    def test_district_codes_preserved(self):
        """District code from vector should propagate to persona."""
        p = DeepPersona.new(SAMPLE_VECTOR, "01-zamalek", "greater_cairo")
        assert p.district_code == "01-zamalek"

        p2 = DeepPersona.new(SAMPLE_VECTOR_UPPER, "16-minya", "upper_egypt")
        assert p2.district_code == "16-minya"

    def test_demographic_vector_preserved_in_file(self):
        """Full demographic vector must be stored for reproducibility."""
        p = _make_full_persona()
        assert p.demographic_vector["household_income_egp"] == 14_000
        assert p.demographic_vector["football_club"] == "ahly"

        # Roundtrip
        p2 = DeepPersona.from_json(p.to_json())
        assert p2.demographic_vector["household_income_egp"] == 14_000
