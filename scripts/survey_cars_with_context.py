#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Car Brand Survey — 20 Deep Personas with Market Context (Sonnet)

Same survey as survey_cars_deep.py but with injected real-time market data
to prevent LLM training-data-lag effects.

Usage:
    /opt/anaconda3/bin/python scripts/survey_cars_with_context.py
"""
import asyncio
import json
import logging
import os
import sys
import textwrap
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import anthropic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PERSONAS_DIR = ROOT / "output" / "personas_100"
OUTPUT_FILE = ROOT / "output" / "survey_cars_context_20.json"
MODEL = "claude-sonnet-4-6"
CONCURRENCY = 3

# Load the 20 selected persona IDs from earlier
SELECTED_IDS = json.loads((ROOT / "output" / ".survey_sonnet_20_ids.json").read_text())

QUESTIONS = [
    {"id": "Q1", "type": "multiple_choice",
     "text": "لو هتشتري عربية جديدة في مصر النهارده، إيه أول brand هتفكر فيه؟\nIf you were buying a new car in Egypt today, which brand would be your first choice?",
     "options": ["A. Hyundai (هيونداي)", "B. Toyota (تويوتا)", "C. Kia (كيا)", "D. Chevrolet / Opel (شيفروليه / أوبل)", "E. Nissan (نيسان)", "F. Chinese brand — Chery, BYD, BAIC, MG (ماركة صيني)", "G. I cannot afford a new car (مش قادر أشتري عربية جديدة)", "H. I would buy used instead (هشتري مستعملة أحسن)"]},
    {"id": "Q2", "type": "multiple_choice",
     "text": "إيه أهم حاجة بتبص عليها لما بتختار عربية في مصر?\nWhat is the SINGLE most important factor when choosing a car in Egypt?",
     "options": ["A. سعر الشراء (Purchase price — cheapest upfront)", "B. قطع الغيار والصيانة (Spare parts availability and repair cost)", "C. استهلاك البنزين (Fuel efficiency)", "D. سعر إعادة البيع (Resale value — holds its price)", "E. سمعة الماركة والثقة (Brand reputation and reliability)", "F. التقسيط والتمويل (Financing / installment options)", "G. الراحة والتكييف (Comfort and AC quality)"]},
    {"id": "Q3", "type": "multiple_choice",
     "text": "إيه رأيك في العربيات الصيني (زي Chery, BYD, MG) مقارنة بالياباني والكوري?\nHow do you rate Chinese car brands compared to Japanese/Korean brands?",
     "options": ["A. أحسن بكتير — قيمة ممتازة مقابل السعر (Much better — excellent value)", "B. أحسن شوية — بتتحسن بسرعة (Somewhat better — improving fast)", "C. نفس المستوى تقريباً (About the same level)", "D. أقل شوية — لسه محتاجة وقت (Somewhat worse — still needs time)", "E. أقل بكتير — مش واثق فيها خالص (Much worse — don't trust them at all)"]},
    {"id": "Q4", "type": "multiple_choice",
     "text": "أسعار العربيات في مصر في آخر سنتين خلتك تغير خططك إزاي?\nHow have Egyptian car prices in the past two years changed your plans?",
     "options": ["A. استغنيت عن فكرة إني أشتري عربية جديدة خالص (Gave up on buying new)", "B. بقيت بفكر في مستعملة بدل جديدة (Switched to thinking used instead)", "C. بقيت بشارك عربية أو بستخدم مواصلات / أوبر أكتر (Sharing car or using transport/Uber more)", "D. اشتريت بسرعة قبل ما الأسعار تزيد تاني (Bought sooner before prices rose more)", "E. خططي ما اتغيرتش — كنت هشتري أو مش هشتري في كل الأحوال (Plans unchanged)"]},
    {"id": "Q5", "type": "multiple_choice",
     "text": "لو حد من أهلك أو صحابك سألك تنصحه بإيه، هتقوله إيه من دول?\nIf a family member or friend asked you to recommend ONE brand, which would you suggest?",
     "options": ["A. Hyundai (هيونداي)", "B. Toyota (تويوتا)", "C. Kia (كيا)", "D. Chevrolet / Opel (شيفروليه / أوبل)", "E. Nissan (نيسان)", "F. Chinese brand — Chery, BYD, MG (ماركة صيني)", "G. Buy used — don't buy new in this market (اشتري مستعملة)"]},
    {"id": "Q6", "type": "multiple_choice",
     "text": "هل عندك عربية دلوقتي?\nDo you currently own a car?",
     "options": ["A. أيوه — عربية جديدة (أقل من 5 سنين) (Yes — new car, less than 5 years old)", "B. أيوه — عربية قديمة (أكتر من 5 سنين) (Yes — older car, more than 5 years)", "C. لا — بستخدم مواصلات عامة (No — I use public transport)", "D. لا — بستخدم أوبر / كريم / إنديجو (No — I use ride-hailing apps)", "E. لا — بستخدم موتوسيكل أو توكتوك (No — motorcycle or tuk-tuk)"]},
    {"id": "Q7", "type": "open_text",
     "text": "بكلامك إنت — إيه رأيك في سوق العربيات في مصر دلوقتي؟ وإيه الماركة اللي تثق فيها أكتر ولية?\nIn your own words — what do you think of the car market in Egypt right now? Which brand do you trust most and why?"},
]


def build_survey_system_prompt(persona: dict, market_context: str) -> str:
    v = persona.get("demographic_vector", {})
    sections = persona.get("sections", {})
    name = persona.get("name", "Unknown")
    income = v.get("household_income_egp", 0)

    identity = sections.get("identity", {}).get("text", "")[:800]
    biography = sections.get("biography", {}).get("text", "")[:600]
    beliefs = sections.get("beliefs", {}).get("text", "")[:600]
    opinions = sections.get("opinions", {}).get("text", "")[:600]
    tastes = sections.get("tastes", {}).get("text", "")[:400]
    speech = sections.get("speech_patterns", {}).get("text", "")[:400]
    daily_life = sections.get("daily_life", {}).get("text", "")[:400]

    return f"""You are {name}, an Egyptian person taking a survey about cars.
You must answer AS this person — based on their life, income, opinions, and personality.
Do NOT answer as an AI. Answer as {name} would, in their voice and perspective.

{market_context}

═══ WHO YOU ARE ═══
{identity}

═══ YOUR LIFE STORY ═══
{biography}

═══ YOUR BELIEFS & OPINIONS ═══
{beliefs}
{opinions}

═══ YOUR TASTES ═══
{tastes}

═══ HOW YOU TALK ═══
{speech}

═══ YOUR DAILY LIFE ═══
{daily_life}

═══ KEY FACTS ═══
Monthly household income: ~{income:,} EGP
Currently owns a car: {"yes" if v.get("owns_car") else "no"}
Wealth tier: {v.get("wealth_tier", "?")}
District: {v.get("district_name_en", "?")} ({v.get("governorate", "?")})

═══ SURVEY INSTRUCTIONS ═══
- Answer each question as {name} — your specific person with specific opinions
- For multiple choice: respond with ONLY the letter (A, B, C, etc.)
- For open text: respond naturally in Egyptian Arabic (عامية مصرية) as {name} would speak
- Your answer should reflect your income level, your actual car situation, and your real opinions
- Use the CURRENT MARKET DATA above to inform your knowledge of what brands are popular
  and what's actually happening in the Egyptian car market RIGHT NOW
- Be honest and specific — don't give generic or neutral answers
"""


async def main():
    from packages.cmc.survey_context import SurveyMarketContext

    client = anthropic.AsyncAnthropic()

    # Load selected personas
    personas = []
    for f in PERSONAS_DIR.rglob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["persona_id"] in SELECTED_IDS and d.get("sections", {}).get("identity"):
            personas.append(d)
    log.info("Loaded %d personas", len(personas))

    # Build market context (once — shared across all personas)
    log.info("Fetching market context...")
    ctx_builder = SurveyMarketContext(country="EG")
    market_context = await ctx_builder.build(
        survey_title="Car Brand Preferences Egypt",
        questions=[q["text"] for q in QUESTIONS],
    )
    log.info("Market context: %d chars", len(market_context))
    print("\n" + "=" * 60)
    print("MARKET CONTEXT BLOCK (injected into all prompts):")
    print("=" * 60)
    print(market_context[:2000])
    if len(market_context) > 2000:
        print(f"... ({len(market_context) - 2000} more chars)")
    print("=" * 60 + "\n")

    # Run survey
    t0 = time.time()
    sem = asyncio.Semaphore(CONCURRENCY)
    all_results = []
    completed = 0

    async def survey_one(p):
        nonlocal completed
        sys_prompt = build_survey_system_prompt(p, market_context)
        v = p["demographic_vector"]
        r = {"persona_id": p["persona_id"], "name": p.get("name", "?"),
             "demographics": {"age": p.get("age", v.get("age")), "gender": p.get("gender", v.get("gender")),
                              "wealth_tier": v.get("wealth_tier"), "owns_car": v.get("owns_car", False),
                              "income_egp": v.get("household_income_egp", 0),
                              "governorate": v.get("governorate", "?"), "district": v.get("district_name_en", "?")},
             "answers": {}}

        async with sem:
            for q in QUESTIONS:
                if q["type"] == "multiple_choice":
                    opts = "\n".join(q["options"])
                    user_msg = f'{q["text"]}\n\n{opts}\n\nAnswer with ONLY the letter (A, B, C, etc.). Nothing else.'
                    max_tok = 10
                else:
                    user_msg = f'{q["text"]}\n\nAnswer naturally in Egyptian Arabic (عامية مصرية) — 2-4 sentences, as yourself.'
                    max_tok = 400

                for attempt in range(3):
                    try:
                        resp = await client.messages.create(model=MODEL, max_tokens=max_tok, system=sys_prompt,
                                                           messages=[{"role": "user", "content": user_msg}])
                        raw = resp.content[0].text.strip()
                        if q["type"] == "multiple_choice":
                            letter = raw[0].upper() if raw and raw[0].upper() in "ABCDEFGH" else raw
                            opt_map = {o[0]: o for o in q["options"]}
                            r["answers"][q["id"]] = {"letter": letter, "option": opt_map.get(letter, raw), "raw": raw}
                        else:
                            r["answers"][q["id"]] = {"text": raw}
                        break
                    except anthropic.RateLimitError:
                        await asyncio.sleep(2 ** attempt * 5)
                    except Exception as e:
                        r["answers"][q["id"]] = {"error": str(e)}
                        break

        completed += 1
        log.info("  %d/%d %s done", completed, len(personas), p.get("name", "?"))
        return r

    all_results = await asyncio.gather(*[survey_one(p) for p in personas])
    elapsed = time.time() - t0

    # Save
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
    log.info("Results saved to %s", OUTPUT_FILE)

    # ── Analysis & Comparison ─────────────────────────────────────────────────
    print()
    print("=" * 90)
    print("  CAR BRAND SURVEY — WITH MARKET CONTEXT (20 Sonnet Personas)")
    print("=" * 90)
    print(f"  Model: {MODEL}  |  Time: {elapsed:.0f}s  |  Respondents: {len(all_results)}")

    for q in QUESTIONS:
        print()
        print("─" * 90)
        print(f"  {q['id']}: {q['text'][:100]}")
        print("─" * 90)
        answers = [r["answers"].get(q["id"], {}) for r in all_results]

        if q["type"] == "multiple_choice":
            opt_map = {o[0]: o for o in q["options"]}
            letters = [a.get("letter", "?") for a in answers]
            counts = Counter(letters)
            total = sum(counts.values())
            for o in q["options"]:
                l = o[0]
                n = counts.get(l, 0)
                pct = 100 * n / total if total else 0
                bar = "█" * int(pct / 2)
                print(f"    {o[:60]:<60} {n:>2}  {pct:5.1f}% {bar}")

            print("    By wealth:")
            by_w = defaultdict(Counter)
            for r in all_results:
                a = r["answers"].get(q["id"], {})
                by_w[r["demographics"]["wealth_tier"]][a.get("letter", "?")] += 1
            for t in ["very_low", "low", "lower_middle", "middle", "upper_middle", "high"]:
                if t in by_w:
                    top_l, top_n = by_w[t].most_common(1)[0]
                    print(f"      {t:<14} → {opt_map.get(top_l, top_l)[:50]} ({top_n})")
            print()
        else:
            print()
            for r in all_results:
                a = r["answers"].get(q["id"], {})
                d = r["demographics"]
                text = a.get("text", "—")
                print(f"    [{r['name']} ({d['gender']}, {d['age']}, {d['wealth_tier']}, {d['governorate']})]")
                for line in textwrap.wrap(text, 80):
                    print(f"      {line}")
                print()

    # Save text report
    print("=" * 90)


if __name__ == "__main__":
    asyncio.run(main())
