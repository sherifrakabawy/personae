#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Demo: RAG-grounded reactions from the 5 pilot personas.

Runs each persona through 3 stimuli and prints their reactions.
Shows the difference from the old generic approach.

Usage:
    /opt/anaconda3/bin/python scripts/demo_deep_reactions.py
"""
import asyncio
import glob
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.WARNING)  # quiet — we want clean output

PILOT_DIR = ROOT / "output" / "pilot_personas" / "mixed"
CHROMA_DIR = ROOT / "output" / "persona_chroma"

STIMULI = [
    {
        "text": "الحكومة قررت رفع سعر الخبز المدعم من 5 قروش لـ 20 قروش اعتبارًا من الشهر الجاي",
        "label": "Bread price increase (bread subsidy up 4x)",
        "platform": "facebook",
    },
    {
        "text": "الأهلي بطل أفريقيا للمرة العاشرة 🔴⚽ #الأهلي_بطل",
        "label": "Al-Ahly wins Africa Cup (10th time)",
        "platform": "facebook",
    },
    {
        "text": "دراسة جديدة: 60% من الشباب المصري بيفكر في الهجرة للخارج. إيه رأيك؟",
        "label": "Survey: 60% of Egyptian youth considering emigration",
        "platform": "facebook",
    },
]


async def react(client, system_prompt: str, user_prompt: str) -> str:
    response = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text.strip()


async def main():
    import anthropic
    from packages.deep_persona.persona.schema import DeepPersona
    from packages.deep_persona.persona.rag import PersonaRAG
    from packages.deep_persona.persona.voice_deep import build_deep_reaction_prompt

    # Load the 5 complete pilot personas
    personas = []
    for f in sorted(glob.glob(str(PILOT_DIR / "**/*.json"), recursive=True)):
        p = DeepPersona.from_json(open(f, encoding="utf-8").read())
        if p.total_tokens() > 0:
            personas.append(p)

    if not personas:
        print("No pilot personas found. Run gen_pilot_personas.py first.")
        return

    print(f"Loaded {len(personas)} personas\n")

    # Index into ChromaDB (fast if already indexed)
    rag = PersonaRAG(chroma_dir=CHROMA_DIR)
    already = set(rag.persona_ids_indexed())
    for p in personas:
        if p.persona_id not in already:
            rag.index_persona(p)
    print(f"RAG index: {rag.stats()['total_chunks']} chunks\n")

    client = anthropic.AsyncAnthropic()

    for stimulus in STIMULI:
        print("=" * 70)
        print(f"STIMULUS: {stimulus['label']}")
        print(f"  \"{stimulus['text']}\"")
        print("=" * 70)

        for p in personas:
            label = f"{p.name or p.persona_id[:8]} | {p.cluster} | {p.gender} | {p.religion} | {p.wealth_tier}"
            print(f"\n→ {label}")

            sys_p, usr_p = build_deep_reaction_prompt(
                p, stimulus["text"], rag,
                platform=stimulus["platform"],
                n_sections=3,
            )
            reaction = await react(client, sys_p, usr_p)
            print(f"  {reaction}")

        print()

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
