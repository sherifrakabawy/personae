#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Generate 100 IPF-calibrated deep personas.

Uses verified marginal distributions (Apr 2026) from Arab Barometer + UN + World Bank.
Mixed mode: Opus for critical sections (beliefs, opinions, emotional_profile, speech_patterns),
Sonnet for the rest (identity, biography, relationships, tastes, media_diet, daily_life, ambitions, secrets).

Estimated: ~$36, ~3-4 hours at concurrency=5.

Usage:
    /opt/anaconda3/bin/python scripts/gen_100_personas.py
"""
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Load .env
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

from packages.deep_persona.district import DistrictRegistry
from packages.deep_persona.ipf.district_sampler import DistrictAnchoredSampler
from packages.deep_persona.persona.generator import PersonaGenerator
from packages.deep_persona.persona.store import PersonaStore
from packages.deep_persona.persona.schema import DeepPersona

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

OUTPUT_DIR = ROOT / "output" / "personas_100"
N_PERSONAS = 100
SEED = 2026
CONCURRENCY = 5


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check for existing personas (resume support)
    store = PersonaStore(OUTPUT_DIR)
    existing = [m["persona_id"] for m in store.list_metadata()] if store.count() > 0 else []
    if existing:
        log.info("Found %d existing personas — will skip those", len(existing))

    # Step 1: Generate IPF-calibrated vectors
    log.info("Generating %d IPF-calibrated demographic vectors (seed=%d)...", N_PERSONAS, SEED)
    registry = DistrictRegistry.load()
    sampler = DistrictAnchoredSampler(registry, seed=SEED)
    vectors = sampler.generate(n=N_PERSONAS)

    # Log distribution summary
    from collections import Counter
    for key in ['gender', 'religion', 'governorate_cluster', 'wealth_tier', 'age']:
        counts = Counter(v.get(key, '?') for v in vectors)
        log.info("  %s: %s", key, dict(counts.most_common()))

    # Step 2: Filter out already-generated vectors
    if existing:
        existing_indices = set()
        for p in store.iter_all():
            idx = p.demographic_vector.get("persona_index")
            if idx is not None:
                existing_indices.add(idx)
        vectors = [v for v in vectors if v.get("persona_index") not in existing_indices]
        log.info("After filtering existing: %d vectors to generate", len(vectors))

    if not vectors:
        log.info("All personas already generated!")
        return

    # Step 3: Generate personas (mixed mode — Opus for critical, Sonnet for rest)
    generator = PersonaGenerator.mixed(
        opus="claude-opus-4-6",
        sonnet="claude-sonnet-4-6",
        concurrency=CONCURRENCY,
    )

    log.info("Starting generation of %d personas (mixed Opus+Sonnet, concurrency=%d)...", len(vectors), CONCURRENCY)
    t0 = time.time()

    completed = 0
    failed = 0

    def progress(done, total):
        nonlocal completed
        completed = done
        elapsed = time.time() - t0
        rate = done / elapsed * 3600 if elapsed > 0 else 0
        eta_min = (total - done) / (done / elapsed) / 60 if done > 0 else 0
        log.info("  Progress: %d/%d (%.0f personas/hr, ETA %.0f min)", done, total, rate, eta_min)

    try:
        personas = await generator.generate_batch(
            vectors, registry=registry, progress_callback=progress
        )
    except Exception as exc:
        log.error("Batch generation failed: %s", exc)
        log.info("Partial results may have been saved — re-run to resume.")
        raise

    # Step 4: Save
    store.save_batch(personas)

    elapsed = time.time() - t0
    total_tokens = sum(p.total_tokens() for p in personas)

    log.info("=" * 60)
    log.info("GENERATION COMPLETE")
    log.info("  Personas: %d", len(personas))
    log.info("  Total output tokens: %d", total_tokens)
    log.info("  Time: %.0f minutes", elapsed / 60)
    log.info("  Rate: %.1f personas/hour", len(personas) / elapsed * 3600)
    log.info("  Output: %s", OUTPUT_DIR)
    log.info("=" * 60)

    # Step 5: Quality check
    log.info("\nQuality check:")
    complete = sum(1 for p in personas if p.is_complete())
    log.info("  Complete (all required sections): %d/%d", complete, len(personas))

    for p in personas:
        missing = p.sections_missing()
        if missing:
            log.warning("  %s missing: %s", p.name or p.persona_id[:12], missing)

    # Diversity check
    names = [p.name for p in personas if p.name]
    unique_names = len(set(names))
    log.info("  Unique names: %d/%d", unique_names, len(names))

    religions = Counter(p.religion for p in personas)
    log.info("  Religion distribution: %s", dict(religions))

    genders = Counter(p.gender for p in personas)
    log.info("  Gender distribution: %s", dict(genders))


if __name__ == "__main__":
    asyncio.run(main())
