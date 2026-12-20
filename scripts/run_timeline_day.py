#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Run M4 Daily Timeline for a specific date (default: today).

Usage:
    /opt/anaconda3/bin/python scripts/run_timeline_day.py [YYYY-MM-DD]
"""
import asyncio
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Load .env
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


async def main():
    target = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()

    from packages.timeline.runner import DailyTimelineRunner

    runner = DailyTimelineRunner(
        personas_dir=ROOT / "output" / "personas_100",
        timeline_dir=ROOT / "output" / "timeline",
    )

    summary = await runner.run_day(target)

    print()
    print("=" * 70)
    print(f"  M4 DAILY TIMELINE — {target}")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k:<25} {v}")
    print("=" * 70)

    # Show a few sample records
    from packages.timeline.store import TimelineStore
    store = TimelineStore(ROOT / "output" / "timeline")

    # Load persona names
    personas = []
    for f in (ROOT / "output" / "personas_100").rglob("*.json"):
        d = json.loads(f.read_text())
        if d.get("name"):
            personas.append(d)

    print()
    print("Sample DayRecords:")
    print("-" * 70)
    for p in personas[:5]:
        rec = store.read_day(p["persona_id"], target)
        if rec:
            v = rec.emotional_state
            events_str = ", ".join(e.description_en for e in rec.personal_events) or "—"
            print(f"  {p['name']:<30} mood={v.valence:+.3f} (Δ={v.mood_delta:+.3f}, traj={v.trajectory:+.3f})")
            print(f"    events: {events_str}")
            print(f"    topics: {len(rec.topics_seen)} seen, top: {rec.top_topic or '—'}")
            if rec.football_result:
                print(f"    football: {rec.football_result} (mood {rec.football_mood:+.3f})")
            if rec.weather_notable:
                print(f"    weather: {rec.weather_notable}")
            if rec.is_significant:
                print(f"    ⭐ SIGNIFICANT: {rec.significance_reason}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
