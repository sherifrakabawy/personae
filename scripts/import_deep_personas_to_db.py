#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Import deep persona files into the social network DB as SocialPersona rows.

Reads all complete DeepPersona JSON files from output/pilot_personas/mixed/,
creates a SocialPersona row for each, and links via deep_persona_id.

Run from the personae/ directory:
    cd apps/api && /opt/anaconda3/bin/python ../../scripts/import_deep_personas_to_db.py

Or:
    cd personae && /opt/anaconda3/bin/python scripts/import_deep_personas_to_db.py
"""
import asyncio
import glob
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps" / "api"))

# Load .env
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PILOT_DIR = ROOT / "output" / "pilot_personas" / "mixed"


def _map_age(age_val) -> str:
    """Map age int/string to SocialPersona age bucket."""
    if not age_val:
        return "18-34"
    try:
        age = int(str(age_val).split("-")[0].strip())
    except (ValueError, AttributeError):
        return "18-34"
    if age < 35:
        return "18-34"
    elif age < 55:
        return "35-54"
    return "55+"


def _map_education(edu: str) -> str:
    """Map DeepPersona education codes to SocialPersona buckets."""
    mapping = {
        "illiterate":          "none",
        "basic_literacy":      "primary",
        "primary":             "primary",
        "preparatory":         "primary",
        "secondary_general":   "secondary",
        "secondary_technical": "secondary",
        "university":          "tertiary",
        "university_plus":     "tertiary",
        "postgraduate":        "tertiary",
    }
    return mapping.get(edu, "secondary")


def _map_wealth(tier: str) -> str:
    """Map DeepPersona wealth tiers to SocialPersona buckets."""
    mapping = {
        "very_low":     "low",
        "low":          "low",
        "lower_middle": "lower_middle",
        "middle":       "upper_middle",
        "upper_middle": "upper_middle",
        "high":         "high",
    }
    return mapping.get(tier, "lower_middle")


def _map_residence(cluster: str, unit_type: str = "") -> str:
    urban_clusters = {"greater_cairo", "alexandria", "canal_zone"}
    if cluster in urban_clusters or unit_type in ("hayy", "city"):
        return "urban"
    return "rural"


async def import_personas():
    from personae.db.session import get_session_context
    from personae.db.models import SocialPersona
    from packages.deep_persona.persona.schema import DeepPersona
    from packages.deep_persona.persona.rag import PersonaRAG
    from sqlmodel import select

    # Load complete personas
    personas = []
    for f in sorted(glob.glob(str(PILOT_DIR / "**/*.json"), recursive=True)):
        p = DeepPersona.from_json(open(f, encoding="utf-8").read())
        if p.total_tokens() > 0:
            personas.append(p)

    if not personas:
        log.error("No complete personas found in %s", PILOT_DIR)
        return

    log.info("Found %d complete deep personas to import", len(personas))

    # Index into RAG (idempotent)
    rag = PersonaRAG()
    already_indexed = set(rag.persona_ids_indexed())
    for p in personas:
        if p.persona_id not in already_indexed:
            rag.index_persona(p)
    log.info("RAG index: %d chunks", rag.stats()["total_chunks"])

    async with get_session_context() as session:
        # Check which deep_persona_ids are already in DB
        existing = (await session.execute(
            select(SocialPersona.deep_persona_id).where(SocialPersona.deep_persona_id.isnot(None))
        )).scalars().all()
        already_imported = set(existing)
        log.info("%d personas already in DB", len(already_imported))

        imported = 0
        for p in personas:
            if p.persona_id in already_imported:
                log.info("Skipping %s (%s) — already in DB", p.name or p.persona_id[:8], p.cluster)
                continue

            v = p.demographic_vector
            residence = _map_residence(p.cluster, v.get("unit_type", ""))

            # Build a FacebookProfile-compatible dict from the deep persona
            # so the existing display_name logic works
            fb_profile = {
                "full_name_ar": p.name or "",
                "full_name_en": p.name or "",
                "backstory": (p.biography.text[:300] if p.biography else ""),
                "speech_style": (p.speech_patterns.text[:200] if p.speech_patterns else ""),
                "recent_life": (p.daily_life.text[:200] if p.daily_life else ""),
            }

            row = SocialPersona(
                seed              = abs(hash(p.persona_id)) % (10**9),
                age               = _map_age(p.age or v.get("age")),
                gender            = p.gender or v.get("gender", "male"),
                residence         = residence,
                education         = _map_education(p.education or v.get("education", "secondary")),
                wealth_tier       = _map_wealth(p.wealth_tier or v.get("wealth_tier", "lower_middle")),
                country           = "eg",
                city              = p.district_code,
                marital_status    = v.get("marital_status"),
                occupation        = p.occupation or v.get("employment"),
                facebook_profile  = fb_profile,
                deep_persona_id   = p.persona_id,
                deep_persona_name = p.name or "",
            )
            session.add(row)
            imported += 1
            log.info("  + %s | %s | %s | %s",
                     p.name or p.persona_id[:8], p.cluster, p.gender, p.wealth_tier)

        await session.commit()
        log.info("Imported %d new personas into DB", imported)

        # Show all deep personas now in DB
        all_deep = (await session.execute(
            select(SocialPersona).where(SocialPersona.deep_persona_id.isnot(None))
        )).scalars().all()
        log.info("\nAll deep personas in DB (%d):", len(all_deep))
        for row in all_deep:
            log.info("  %s | %s | %s | %s | %s",
                     row.deep_persona_name or "(unnamed)", row.deep_persona_id[:8],
                     row.city, row.gender, row.wealth_tier)


if __name__ == "__main__":
    asyncio.run(import_personas())
