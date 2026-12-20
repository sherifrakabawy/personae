# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Egyptian news site scraper — direct headline extraction from major news sites.

Uses Wayback Machine for historical pages (not RSS — RSS archives are sparse).
For recent months: scrapes the live sites directly.

Strategy: most Egyptian news sites have dated archive pages:
  - youm7.com/Section/أخبار-عاجلة/65/YYYY/M/D
  - masrawy.com/news/YYYY/M/D
  - shorouk.com/news/YYYY-MM-DD

We scrape the daily archive pages via Wayback, extract headlines.

Usage:
    python -m packages.world_corpus.scrapers.news_sites --year 2023 --month 6
"""
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import re
from datetime import date, timedelta
from typing import Optional

from ..schema import NewsEvent, raw_path

logger = logging.getLogger(__name__)

_HTML_TAG = re.compile(r'<[^>]+>')
_WHITESPACE = re.compile(r'\s+')

# ── Site configs ─────────────────────────────────────────────────────────────

# Strategy: scrape homepages via Wayback Machine for historical dates.
# Archive-style date URLs mostly don't work for Egyptian sites.
# Wayback snapshots of the homepage capture that day's headlines.
SITES = [
    {
        "name": "youm7",
        "homepage": "https://www.youm7.com/",
        "language": "ar",
        "tags": ["general", "news"],
    },
    {
        "name": "shorouk",
        "homepage": "https://www.shorouknews.com/",
        "archive_pattern": "https://www.shorouknews.com/all-news/{year}-{month:02d}-{day:02d}",
        "language": "ar",
        "tags": ["general", "politics"],
    },
    {
        "name": "masrawy",
        "homepage": "https://www.masrawy.com/news",
        "language": "ar",
        "tags": ["general"],
    },
    {
        "name": "ahram",
        "homepage": "https://gate.ahram.org.eg/",
        "language": "ar",
        "tags": ["general", "politics"],
    },
    {
        "name": "dostor",
        "homepage": "https://www.dostor.org/",
        "language": "ar",
        "tags": ["politics", "opinion"],
    },
    {
        "name": "filgoal",
        "homepage": "https://www.filgoal.com/",
        "archive_pattern": "https://www.filgoal.com/news/archive/{year}/{month}/{day}",
        "language": "ar",
        "tags": ["sports", "football"],
    },
    {
        "name": "elcinema",
        "homepage": "https://www.elcinema.com/",
        "language": "ar",
        "tags": ["entertainment", "movies"],
    },
]

_CATEGORY_KEYWORDS = {
    "political":      ["حكومة", "وزير", "رئيس", "برلمان", "سياسة", "انتخاب", "قانون"],
    "economic":       ["اقتصاد", "أسعار", "دولار", "جنيه", "تضخم", "بنزين", "بورصة"],
    "security":       ["أمن", "شرطة", "جيش", "حادث", "اعتقال", "تفجير"],
    "sports":         ["كرة", "مباراة", "دوري", "أهلي", "زمالك", "منتخب", "هدف"],
    "entertainment":  ["فيلم", "مسلسل", "فنان", "أغنية", "رمضان مسلسل", "سينما"],
    "religious":      ["أزهر", "كنيسة", "فتوى", "رمضان", "عيد", "مسجد"],
}


def _classify(title: str, site_tags: list[str]) -> str:
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in title for kw in keywords):
            return cat
    for tag in site_tags:
        if tag in ("sports", "football"):
            return "sports"
        if tag == "politics":
            return "political"
    return "general"


def _is_arabic_headline(text: str) -> bool:
    """Filter out navigation, ads, section headers, and non-headline text."""
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    if arabic_chars < 8:
        return False
    # Must be a real sentence/headline, not a nav item
    if len(text) < 20:
        return False
    # Filter common non-headline patterns
    skip = [
        "تسجيل", "اشترك", "المزيد", "اقرأ أيضا", "تابعنا", "الرئيسية",
        "إعلان", "javascript", "cookie", "©", "سياسة الخصوصية",
        "الأكثر قراءة", "الأكثر مشاهدة", "تنسيق الجامعات",
        "الطريق إلى البرلمان", "مواعيد المباريات", "مواقيت الصلاة",
        "شئون عربية", "الصحة والمنوعات", "تحقيقات ومتابعات",
        "الموقع الرسمى", "جميع الحقوق", "اتصل بنا", "من نحن",
        "اتصالات وتكنولوجيا", "النشرة الاقتصادية",
        "الدوري الإنجليزي", "الدوري الإسباني", "الدوري الألماني",
        "الدوري الإيطالي", "دوري أبطال أوروبا",  # section headers, not news
        "افلام السينما في مصر",  # section header
    ]
    if any(s in text for s in skip):
        return False
    # Must contain a verb or event indicator (real headlines have action)
    # Simple heuristic: at least 3 words
    if len(text.split()) < 3:
        return False
    return True


async def _fetch_page(client, url: str) -> str:
    """Fetch a page, trying Wayback first for historical, then direct."""
    try:
        resp = await client.get(url, follow_redirects=True)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass
    return ""


async def _fetch_via_wayback(client, url: str, target_date: date) -> str:
    """Fetch a page from Wayback Machine closest to target date."""
    ts = target_date.strftime("%Y%m%d")
    wb_url = f"https://web.archive.org/web/{ts}/{url}"
    try:
        resp = await client.get(wb_url, follow_redirects=True)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass
    return ""


def _extract_headlines(html: str, site: dict) -> list[str]:
    """Extract Arabic headlines from page HTML using multiple strategies."""
    matches = []

    # Strategy 1: headlines in <a> tags (most common)
    for m in re.findall(r'<a[^>]*>([^<]{15,200})</a>', html):
        matches.append(m)

    # Strategy 2: headlines in <h1-h4> tags
    for m in re.findall(r'<h[1-4][^>]*>(.*?)</h[1-4]>', html, re.DOTALL):
        clean = _HTML_TAG.sub('', m).strip()
        if len(clean) >= 15:
            matches.append(clean)

    # Strategy 3: title attributes
    for m in re.findall(r'title="([^"]{15,200})"', html):
        matches.append(m)

    # Strategy 4: og:description and meta descriptions
    for m in re.findall(r'content="([^"]{20,300})"', html):
        if any('\u0600' <= c <= '\u06FF' for c in m):
            matches.append(m)

    return matches


async def _scrape_site_day(client, site: dict, target_date: date) -> list[NewsEvent]:
    """Scrape headlines from one site for one day."""
    html = ""
    now = date.today()

    # If site has a specific archive pattern, try that first
    if "archive_pattern" in site:
        url = site["archive_pattern"].format(
            year=target_date.year,
            month=target_date.month,
            day=target_date.day,
        )
        html = await _fetch_page(client, url)
        if not html or len(html) < 1000:
            html = await _fetch_via_wayback(client, url, target_date)

    # Main strategy: Wayback snapshot of homepage
    if (not html or len(html) < 1000) and "homepage" in site:
        homepage = site["homepage"]
        if (now - target_date).days <= 2:
            # Recent: fetch live
            html = await _fetch_page(client, homepage)
        else:
            # Historical: Wayback
            html = await _fetch_via_wayback(client, homepage, target_date)

    if not html or len(html) < 500:
        return []

    # Extract all candidate headlines
    raw_matches = _extract_headlines(html, site)

    events = []
    seen: set[str] = set()
    for raw in raw_matches:
        text = _HTML_TAG.sub('', raw).strip()
        text = _WHITESPACE.sub(' ', text)

        if not text or text in seen or not _is_arabic_headline(text):
            continue
        if len(text) < 15 or len(text) > 300:
            continue
        seen.add(text)

        events.append(NewsEvent(
            headline_raw=text,
            category=_classify(text, site.get("tags", [])),
            source=f"site:{site['name']}",
            language=site.get("language", "ar"),
        ))

    return events


async def backfill_month(year: int, month: int, output_dir: pathlib.Path) -> dict:
    """Backfill one month of news from all Egyptian sites."""
    import httpx

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{year}-{month:02d}.jsonl"

    if out_file.exists():
        logger.info("Already exists: %s — skipping", out_file)
        return {"skipped": True}

    start = date(year, month, 1)
    end = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)

    all_events: list[NewsEvent] = []
    seen_titles: set[str] = set()

    headers = {"User-Agent": "PersonaeBot/1.0 (research project)"}
    async with httpx.AsyncClient(timeout=20.0, headers=headers, follow_redirects=True) as client:
        # Sample 4 days per month (1st, 8th, 15th, 22nd) to stay within rate limits
        sample_days = [1, 8, 15, 22]

        for day_num in sample_days:
            try:
                target = date(year, month, min(day_num, end.day))
            except ValueError:
                continue

            for site in SITES:
                events = await _scrape_site_day(client, site, target)
                for e in events:
                    if e.headline_raw not in seen_titles:
                        seen_titles.add(e.headline_raw)
                        all_events.append(e)

                await asyncio.sleep(2)  # polite rate limit per site

            await asyncio.sleep(1)

    # Write
    with open(out_file, "w", encoding="utf-8") as f:
        for e in all_events:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")

    cats = {}
    for e in all_events:
        cats[e.category] = cats.get(e.category, 0) + 1

    logger.info("News sites %04d-%02d: %d headlines from %d sites %s",
                year, month, len(all_events), len(SITES), cats)
    return {"events": len(all_events), "categories": cats}


async def backfill_year(year: int):
    output_dir = raw_path("news_sites", year)
    for month in range(1, 13):
        await backfill_month(year, month, output_dir)
        await asyncio.sleep(2)


async def backfill_range(start_year: int = 2020, end_year: int = 2026):
    for year in range(start_year, end_year + 1):
        await backfill_year(year)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--month", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.month:
        asyncio.run(backfill_month(args.year, args.month, raw_path("news_sites", args.year)))
    else:
        asyncio.run(backfill_year(args.year))
