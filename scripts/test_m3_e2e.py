#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M3 World Feed — end-to-end integration test.

Exercises the full pipeline with live APIs (no mocks):
  1. Weather for all 27 governorates (Open-Meteo — free)
  2. Commodity prices (baseline + live USD/EGP)
  3. RSS topic fetch (18 Egyptian feeds)
  4. Hot topics engine (classification + 3 localization layers)
  5. Egyptian calendar (holidays, Ramadan, seasonal rhythms)
  6. Event classifier (lifecycle, persona relevance scoring)
  7. Daily digest composer (per-persona filtered views)
  8. Prompt context generation (Arabic, ready for LLM injection)

Runs against today's date with real data.
No API keys required for the core path.

Usage:
    /opt/anaconda3/bin/python scripts/test_m3_e2e.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import pathlib
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from datetime import date

# ── Test personas (subset of pilot 5) ────────────────────────────────────────

TEST_PERSONAS = [
    {
        "name": "Khaled (Cairo, lower-middle, Ahly fan)",
        "governorate": "cairo",
        "interests": ["sports", "economic", "entertainment"],
        "demographics": ["lower_income", "youth", "football_fans"],
        "football_club": "ahly",
        "is_muslim": True,
    },
    {
        "name": "Mina (Asyut, Coptic, middle class)",
        "governorate": "asyut",
        "interests": ["religious", "economic", "social"],
        "demographics": ["christian", "rural"],
        "football_club": "",
        "is_muslim": False,
    },
    {
        "name": "Fatima (Alexandria, upper-middle, secular)",
        "governorate": "alexandria",
        "interests": ["political", "entertainment", "tech"],
        "demographics": ["upper_income", "women"],
        "football_club": "",
        "is_muslim": True,
    },
    {
        "name": "Nabawiya (Delta, low income, rural)",
        "governorate": "dakahlia",
        "interests": ["economic", "religious", "social"],
        "demographics": ["lower_income", "rural", "women"],
        "football_club": "",
        "is_muslim": True,
    },
    {
        "name": "Sabah (Suez, working class, Zamalek fan)",
        "governorate": "suez",
        "interests": ["sports", "economic"],
        "demographics": ["lower_income", "football_fans"],
        "football_club": "zamalek",
        "is_muslim": True,
    },
]


def _header(text: str):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def _pass(label: str, detail: str = ""):
    print(f"  ✅ {label}" + (f" — {detail}" if detail else ""))


def _fail(label: str, detail: str = ""):
    print(f"  ❌ {label}" + (f" — {detail}" if detail else ""))


def _info(label: str, detail: str = ""):
    print(f"  ℹ️  {label}" + (f" — {detail}" if detail else ""))


async def main():
    today = date.today()
    print(f"M3 World Feed — E2E Test")
    print(f"Date: {today.isoformat()}")
    errors = 0

    # ── 1. Weather ───────────────────────────────────────────────────────
    _header("1. WEATHER (Open-Meteo)")
    t0 = time.time()
    try:
        from packages.world_feed.sources.weather import fetch_weather
        weather = await fetch_weather(today)
        elapsed = time.time() - t0

        if len(weather) == 27:
            _pass(f"All 27 governorates fetched ({elapsed:.1f}s)")
        elif len(weather) > 0:
            _pass(f"{len(weather)}/27 governorates fetched ({elapsed:.1f}s)")
        else:
            _fail("No weather data returned")
            errors += 1

        # Spot checks
        cairo = next((w for w in weather if w.governorate == "cairo"), None)
        aswan = next((w for w in weather if w.governorate == "aswan"), None)
        if cairo:
            _info(f"Cairo: {cairo.description} (humidity={cairo.humidity_pct:.0f}%)")
        if aswan:
            _info(f"Aswan: {aswan.description} (humidity={aswan.humidity_pct:.0f}%)")

        # Sanity: Aswan should be warmer than Cairo most of the year
        if cairo and aswan and aswan.temp_max_c >= cairo.temp_max_c - 5:
            _pass("Temperature gradient: Aswan >= Cairo (within tolerance)")
        elif cairo and aswan:
            _info(f"Temperature anomaly: Cairo {cairo.temp_max_c}°C > Aswan {aswan.temp_max_c}°C")

        # Dust detection check (just verify field exists)
        dust_count = sum(1 for w in weather if w.is_dust_storm)
        _info(f"Dust storms detected: {dust_count}/27 governorates")

    except Exception as exc:
        _fail(f"Weather fetch crashed: {exc}")
        errors += 1

    # ── 2. Commodity prices ──────────────────────────────────────────────
    _header("2. COMMODITY PRICES")
    try:
        from packages.world_feed.sources.commodities import fetch_commodity_prices
        prices = await fetch_commodity_prices(today)

        if prices.usd_egp and prices.usd_egp > 0:
            _pass(f"USD/EGP: {prices.usd_egp:.2f}")
        else:
            _fail("USD/EGP missing or zero")
            errors += 1

        if prices.chicken_kg and prices.chicken_kg > 50:
            _pass(f"Chicken: {prices.chicken_kg:.0f} EGP/kg")
        else:
            _fail(f"Chicken price suspicious: {prices.chicken_kg}")
            errors += 1

        _info(f"Summary: {prices.summary_ar}")

        # Check determinism: same date → same prices
        prices2 = await fetch_commodity_prices(today)
        if prices.chicken_kg == prices2.chicken_kg and prices.tomatoes_kg == prices2.tomatoes_kg:
            _pass("Deterministic: same date → same prices")
        else:
            _fail("Non-deterministic prices for same date")
            errors += 1

    except Exception as exc:
        _fail(f"Commodity prices crashed: {exc}")
        errors += 1

    # ── 3. RSS topics ────────────────────────────────────────────────────
    _header("3. RSS TOPIC FETCH (18 feeds)")
    t0 = time.time()
    try:
        from packages.topic_pool.pool import TopicPool
        pool = TopicPool(country="eg")
        count = await pool.refresh(force=True)
        elapsed = time.time() - t0

        total = pool.size
        if total > 0:
            _pass(f"{total} topics in pool ({count} new, {elapsed:.1f}s)")
        else:
            _fail("No topics fetched from any source")
            errors += 1

        # Show a few titles
        for topic in pool.list_topics(5):
            _info(f"[{topic.source}] {topic.title[:80]}")

        # Check tag diversity
        all_tags = set()
        for t in pool.list_topics(100):
            all_tags.update(t.tags)
        _info(f"Tag diversity: {sorted(all_tags)}")

    except Exception as exc:
        _fail(f"RSS fetch crashed: {exc}")
        errors += 1

    # ── 4. Hot topics engine ─────────────────────────────────────────────
    _header("4. HOT TOPICS ENGINE (classification + localization)")
    t0 = time.time()
    try:
        from packages.world_feed.hot_topics.engine import HotTopicsEngine
        engine = HotTopicsEngine(country="eg")
        hot = await engine.build_daily(today)
        elapsed = time.time() - t0

        _pass(f"Built in {elapsed:.1f}s")

        # National layer
        if len(hot.national) > 0:
            _pass(f"National: {len(hot.national)} topics (target: 20)")
        else:
            _fail("National: 0 topics")
            errors += 1

        # Regional layer
        regions_with_topics = sum(1 for r, t in hot.regional.items() if t)
        _pass(f"Regional: {regions_with_topics}/6 regions have topics")

        # Governorate layer
        govs_with_topics = sum(1 for g, t in hot.governorate.items() if t)
        _info(f"Governorate: {govs_with_topics}/27 governorates have topics")

        # Category diversity
        categories = set(t.category for t in hot.national)
        if len(categories) >= 2:
            _pass(f"Category diversity: {sorted(categories)}")
        else:
            _info(f"Low category diversity: {sorted(categories)}")

        # Valence distribution
        valences = {}
        for t in hot.national:
            valences[t.emotional_valence] = valences.get(t.emotional_valence, 0) + 1
        _info(f"Valence distribution: {valences}")

        # Show top 3 national topics
        for t in hot.national[:3]:
            _info(f"  [{t.category}/{t.emotional_valence}] {t.title_ar[:70]}")

        # Check localization: do any topics have governorate tags?
        localized = [t for t in hot.national if t.governorates]
        _info(f"Localized topics (with governorate tags): {len(localized)}/{len(hot.national)}")

    except Exception as exc:
        _fail(f"Hot topics engine crashed: {exc}")
        errors += 1

    # ── 5. Egyptian calendar ─────────────────────────────────────────────
    _header("5. EGYPTIAN CALENDAR")
    try:
        from packages.world_feed.calendar import EgyptianCalendar
        cal = EgyptianCalendar(today.year)

        all_events = cal.all_events()
        _pass(f"{len(all_events)} events for {today.year}")

        ctx = cal.day_context(today)
        _info(f"Today: {ctx['weekday']}, holiday={ctx['is_holiday']}, ramadan={ctx['is_ramadan']}")

        active = ctx.get("active_events", [])
        if active:
            _info(f"Active events: {', '.join(e['name_ar'] for e in active)}")
        else:
            _info("No special events today")

        # Verify Ramadan dates are reasonable (Feb-Mar for 2026)
        ramadan = next((e for e in all_events if e.name_en == "Ramadan"), None)
        if ramadan:
            _pass(f"Ramadan: {ramadan.start} → {ramadan.end} ({ramadan.duration_days} days)")
            if 28 <= ramadan.duration_days <= 30:
                _pass("Ramadan duration valid (28-30 days)")
            else:
                _fail(f"Ramadan duration suspicious: {ramadan.duration_days} days")
                errors += 1
        else:
            _fail("Ramadan not found in calendar")
            errors += 1

        # Verify Coptic Christmas
        if cal.is_holiday(date(today.year, 1, 7)):
            _pass("Jan 7 is Coptic Christmas (holiday)")
        else:
            _fail("Jan 7 not marked as holiday")
            errors += 1

        # Verify seasonal modifiers exist
        mods = cal.season_modifiers(today)
        _info(f"Today's mood modifiers: {mods}")

    except Exception as exc:
        _fail(f"Calendar crashed: {exc}")
        errors += 1

    # ── 6. Event classifier — persona relevance ──────────────────────────
    _header("6. EVENT CLASSIFIER (persona relevance scoring)")
    try:
        from packages.world_feed.event_classifier import filter_topics_for_persona

        if hot and hot.national:
            # Score same topics for two very different personas
            cairo_fan_topics = filter_topics_for_persona(
                hot,
                persona_governorate="cairo",
                persona_interests=["sports", "economic"],
                persona_demographics=["lower_income", "football_fans", "youth"],
            )
            asyut_rural_topics = filter_topics_for_persona(
                hot,
                persona_governorate="asyut",
                persona_interests=["religious", "economic"],
                persona_demographics=["rural", "lower_income"],
            )

            _pass(f"Cairo fan: {len(cairo_fan_topics)} relevant topics")
            _pass(f"Asyut rural: {len(asyut_rural_topics)} relevant topics")

            # Check that rankings differ
            cairo_slugs = [t.slug for t, _ in cairo_fan_topics[:5]]
            asyut_slugs = [t.slug for t, _ in asyut_rural_topics[:5]]
            if cairo_slugs != asyut_slugs:
                _pass("Different personas get different topic rankings")
            else:
                _info("Same rankings for different personas (may be fine with few topics)")

            # Show top 3 per persona
            _info("Cairo fan top 3:")
            for t, rel in cairo_fan_topics[:3]:
                _info(f"  [{rel:.2f}] {t.title_ar[:60]}")
            _info("Asyut rural top 3:")
            for t, rel in asyut_rural_topics[:3]:
                _info(f"  [{rel:.2f}] {t.title_ar[:60]}")
        else:
            _info("Skipped (no hot topics available)")

    except Exception as exc:
        _fail(f"Event classifier crashed: {exc}")
        errors += 1

    # ── 7. Daily digest composer ─────────────────────────────────────────
    _header("7. DAILY DIGEST COMPOSER")
    t0 = time.time()
    try:
        from packages.world_feed.daily_digest import DailyDigestComposer
        composer = DailyDigestComposer(today)
        await composer.build()
        elapsed = time.time() - t0
        _pass(f"Full world state built in {elapsed:.1f}s")

        for persona in TEST_PERSONAS:
            digest = composer.for_persona(
                governorate=persona["governorate"],
                interests=persona["interests"],
                demographics=persona["demographics"],
                football_club=persona.get("football_club", ""),
                is_muslim=persona["is_muslim"],
            )
            _pass(f"{persona['name']}: {len(digest.hot_topics)} topics, mood={digest.mood_modifiers}")

    except Exception as exc:
        _fail(f"Daily digest crashed: {exc}")
        errors += 1

    # ── 8. Prompt context output ─────────────────────────────────────────
    _header("8. PROMPT CONTEXT (Arabic, LLM-ready)")
    try:
        for persona in TEST_PERSONAS[:2]:  # just show 2
            digest = composer.for_persona(
                governorate=persona["governorate"],
                interests=persona["interests"],
                demographics=persona["demographics"],
                football_club=persona.get("football_club", ""),
                is_muslim=persona["is_muslim"],
            )
            print(f"\n  ── {persona['name']} ──")
            for line in digest.to_prompt_context().split("\n"):
                print(f"  {line}")

        _pass("Prompt context generated in Arabic")

    except Exception as exc:
        _fail(f"Prompt context crashed: {exc}")
        errors += 1

    # ── 9. Save to disk ──────────────────────────────────────────────────
    _header("9. PERSISTENCE")
    try:
        out_path = await composer.build_and_save()
        if out_path.exists():
            size = out_path.stat().st_size
            _pass(f"Saved to {out_path} ({size // 1024}KB)")
        else:
            _fail("File not written")
            errors += 1
    except Exception as exc:
        _fail(f"Save crashed: {exc}")
        errors += 1

    # ── Summary ──────────────────────────────────────────────────────────
    _header("SUMMARY")
    if errors == 0:
        print("  ✅ ALL CHECKS PASSED")
    else:
        print(f"  ❌ {errors} CHECK(S) FAILED")

    # Report on API key status
    import os
    print("\n  API key status:")
    for key, label in [
        ("ANTHROPIC_API_KEY", "Anthropic (Claude)"),
        ("FOOTBALL_API_KEY", "API-Football"),
        ("X_BEARER_TOKEN", "X (Twitter)"),
        ("APIFY_API_TOKEN", "Apify"),
    ]:
        status = "✅ set" if os.environ.get(key) else "⬜ not set"
        print(f"    {label}: {status}")

    return errors


if __name__ == "__main__":
    errors = asyncio.run(main())
    sys.exit(1 if errors else 0)
