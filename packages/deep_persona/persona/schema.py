# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Deep Persona File schema — M2.

A DeepPersona is a rich, specific individual grounded in:
  - A demographic vector (from DistrictAnchoredSampler)
  - A district profile (DataField provenance)
  - LLM-generated narrative sections conditioned on both

The schema is designed so every section is independently queryable for
RAG retrieval (M5): each section becomes a separate embedding chunk so
the reaction engine can retrieve only the relevant slice.

Sections:
  identity          — name, age, appearance, household
  biography         — life story, formative events, turning points
  relationships     — family, friends, rivals, social circle
  beliefs           — religion, politics, values, worldview
  opinions          — specific stated opinions on 20+ topics
  tastes            — food, music, football, media, fashion
  media_diet        — which pages/channels/accounts they follow
  emotional_profile — what triggers joy/anger/fear/pride, coping style
  speech_patterns   — vocabulary, topics they avoid, humor style, rants
  daily_life        — typical weekday/weekend, routines, complaints
  ambitions         — goals, fears, what they want for children
  secrets           — things they don't say publicly (self-censorship layer)

Every section stores:
  - text: the narrative content (Arabic or Egyptian Arabic)
  - keywords: extracted for fast filtering
  - generated_at: ISO timestamp
  - model: which Claude model generated it
  - tokens: approximate token count for cost tracking
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Any


class PersonaSection:
    """
    One narrative section of a deep persona file.

    text      — the actual narrative content
    keywords  — list of extracted keywords (for fast pre-filter before embedding)
    model     — model used to generate (e.g. 'claude-opus-4-6')
    tokens    — approximate token count
    """
    __slots__ = ("text", "keywords", "generated_at", "model", "tokens")

    def __init__(
        self,
        text: str,
        keywords: list[str] = None,
        generated_at: str = None,
        model: str = "",
        tokens: int = 0,
    ):
        self.text = text
        self.keywords = keywords or []
        self.generated_at = generated_at or datetime.utcnow().isoformat()
        self.model = model
        self.tokens = tokens

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "keywords": self.keywords,
            "generated_at": self.generated_at,
            "model": self.model,
            "tokens": self.tokens,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PersonaSection":
        return cls(
            text=d["text"],
            keywords=d.get("keywords", []),
            generated_at=d.get("generated_at", ""),
            model=d.get("model", ""),
            tokens=d.get("tokens", 0),
        )

    def __repr__(self):
        preview = self.text[:80].replace("\n", " ")
        return f"PersonaSection({len(self.text)} chars, {self.tokens} tokens: '{preview}...')"


@dataclass
class DeepPersona:
    """
    Full deep persona file.

    The persona_id is stable across sessions — it's used to look up the
    persona's memory, stored posts, and reaction history.

    demographic_vector: the raw IPF + district vector this persona was seeded from
    district_code:      CAPMAS district code — links back to DistrictProfile
    generated_at:       ISO timestamp of generation
    schema_version:     incremented when section structure changes

    Sections (all PersonaSection):
      identity, biography, relationships, beliefs, opinions, tastes,
      media_diet, emotional_profile, speech_patterns, daily_life,
      ambitions, secrets
    """
    # ── Identity ──────────────────────────────────────────────────────────────
    persona_id: str                        # stable UUID
    district_code: str
    cluster: str
    demographic_vector: dict               # full IPF vector (income, assets, etc.)
    generated_at: str
    schema_version: str = "2.0"

    # ── Narrative sections ────────────────────────────────────────────────────
    identity: Optional[PersonaSection] = None
    biography: Optional[PersonaSection] = None
    relationships: Optional[PersonaSection] = None
    beliefs: Optional[PersonaSection] = None
    opinions: Optional[PersonaSection] = None
    tastes: Optional[PersonaSection] = None
    media_diet: Optional[PersonaSection] = None
    emotional_profile: Optional[PersonaSection] = None
    speech_patterns: Optional[PersonaSection] = None
    daily_life: Optional[PersonaSection] = None
    ambitions: Optional[PersonaSection] = None
    secrets: Optional[PersonaSection] = None

    # ── Structured extracts (fast access without embedding) ──────────────────
    # These are extracted from the narrative sections for quick lookups
    name: str = ""                          # from identity
    age: int = 0                            # from demographic_vector
    gender: str = ""                        # from demographic_vector
    religion: str = ""                      # from demographic_vector
    wealth_tier: str = ""                   # from demographic_vector
    education: str = ""                     # from demographic_vector
    occupation: str = ""                    # from demographic_vector
    dialect_variant: str = ""              # from district profile
    football_club: str = ""                 # from demographic_vector
    political_orientation: str = ""         # from demographic_vector
    trust_in_army: str = ""                 # from demographic_vector

    SECTION_NAMES = [
        "identity", "biography", "relationships", "beliefs", "opinions",
        "tastes", "media_diet", "emotional_profile", "speech_patterns",
        "daily_life", "ambitions", "secrets",
    ]

    REQUIRED_SECTIONS = [
        "identity", "biography", "beliefs", "opinions",
        "emotional_profile", "speech_patterns",
    ]

    # Minimum token count per required section (validation gate)
    MIN_TOKENS = {
        "identity": 150,
        "biography": 300,
        "beliefs": 250,
        "opinions": 400,
        "emotional_profile": 200,
        "speech_patterns": 200,
    }

    def sections_present(self) -> list[str]:
        return [s for s in self.SECTION_NAMES if getattr(self, s) is not None]

    def sections_missing(self) -> list[str]:
        return [s for s in self.REQUIRED_SECTIONS if getattr(self, s) is None]

    def total_tokens(self) -> int:
        total = 0
        for s in self.SECTION_NAMES:
            sec = getattr(self, s)
            if sec:
                total += sec.tokens
        return total

    def is_complete(self) -> bool:
        return len(self.sections_missing()) == 0

    def section_texts(self) -> dict[str, str]:
        """Returns {section_name: text} for all present sections."""
        return {
            s: getattr(self, s).text
            for s in self.SECTION_NAMES
            if getattr(self, s) is not None
        }

    def to_dict(self) -> dict:
        d = {
            "persona_id": self.persona_id,
            "district_code": self.district_code,
            "cluster": self.cluster,
            "demographic_vector": self.demographic_vector,
            "generated_at": self.generated_at,
            "schema_version": self.schema_version,
            "name": self.name,
            "age": self.age,
            "gender": self.gender,
            "religion": self.religion,
            "wealth_tier": self.wealth_tier,
            "education": self.education,
            "occupation": self.occupation,
            "dialect_variant": self.dialect_variant,
            "football_club": self.football_club,
            "political_orientation": self.political_orientation,
            "trust_in_army": self.trust_in_army,
            "sections": {},
        }
        for s in self.SECTION_NAMES:
            sec = getattr(self, s)
            if sec is not None:
                d["sections"][s] = sec.to_dict()
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "DeepPersona":
        sections = d.get("sections", {})
        kwargs = {
            "persona_id": d["persona_id"],
            "district_code": d["district_code"],
            "cluster": d["cluster"],
            "demographic_vector": d["demographic_vector"],
            "generated_at": d["generated_at"],
            "schema_version": d.get("schema_version", "2.0"),
            "name": d.get("name", ""),
            "age": d.get("age", 0),
            "gender": d.get("gender", ""),
            "religion": d.get("religion", ""),
            "wealth_tier": d.get("wealth_tier", ""),
            "education": d.get("education", ""),
            "occupation": d.get("occupation", ""),
            "dialect_variant": d.get("dialect_variant", ""),
            "football_club": d.get("football_club", ""),
            "political_orientation": d.get("political_orientation", ""),
            "trust_in_army": d.get("trust_in_army", ""),
        }
        for s in cls.SECTION_NAMES:
            if s in sections:
                kwargs[s] = PersonaSection.from_dict(sections[s])
        return cls(**kwargs)

    @classmethod
    def from_json(cls, s: str) -> "DeepPersona":
        return cls.from_dict(json.loads(s))

    @classmethod
    def new(cls, demographic_vector: dict, district_code: str, cluster: str) -> "DeepPersona":
        """Create an empty DeepPersona stub from a demographic vector."""
        v = demographic_vector
        return cls(
            persona_id=str(uuid.uuid4()),
            district_code=district_code,
            cluster=cluster,
            demographic_vector=demographic_vector,
            generated_at=datetime.utcnow().isoformat(),
            age=v.get("age") or v.get("age_group", 0),
            gender=v.get("gender", ""),
            religion=v.get("religion", ""),
            wealth_tier=v.get("wealth_tier", ""),
            education=v.get("education", ""),
            occupation=v.get("employment", ""),
            dialect_variant=v.get("dialect_variant", "cairene"),
            football_club=v.get("football_club", ""),
            political_orientation=v.get("political_orientation", ""),
            trust_in_army=v.get("trust_in_army", ""),
        )

    def __repr__(self):
        name = self.name or "(unnamed)"
        return (
            f"DeepPersona({name}, {self.age}, {self.gender}, "
            f"{self.religion}, {self.wealth_tier}, {self.district_code}, "
            f"sections={self.sections_present()})"
        )
