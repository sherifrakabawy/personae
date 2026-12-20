# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
Sophisticated web image scraper using Playwright with full browser evasion.

Handles:
- Google Images (intercepts XHR responses to extract full-resolution image URLs)
- Bing Images (murl JSON field extraction)
- Pinterest (CDN URL extraction from page JSON)
- Generic image-heavy pages

The scraper rotates User-Agents, uses realistic viewport/locale/timezone settings,
simulates human scroll behaviour, and intercepts network responses to capture
image CDN URLs that are not present in static HTML.
"""
from __future__ import annotations

import os

import asyncio
import json
import logging
import re
import urllib.parse
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# ── Browser fingerprinting evasion ─────────────────────────────────────────

_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
]

# Optional: path to a Chrome/Chromium binary for Playwright. Leave unset to use
# Playwright's bundled browser.
_CHROME_EXE_MAC = os.environ.get("PLAYWRIGHT_CHROME_PATH", "")

_STEALTH_SCRIPT = """
// Overwrite the 'webdriver' property to hide Playwright's presence
Object.defineProperty(navigator, 'webdriver', { get: () => false });
// Fake plugins list
Object.defineProperty(navigator, 'plugins', { get: () => [1,2,3,4,5] });
// Fake languages
Object.defineProperty(navigator, 'languages', { get: () => ['ar-EG', 'ar', 'en-US', 'en'] });
"""


async def _make_browser(pw, locale: str = "ar-EG", headless: bool = True):
    import random
    exe = _CHROME_EXE_MAC if _CHROME_EXE_MAC and Path(_CHROME_EXE_MAC).exists() else None
    browser = await pw.chromium.launch(
        headless=headless,
        executable_path=exe,
        args=[
            "--no-sandbox",
            "--disable-blink-features=AutomationControlled",
            "--disable-dev-shm-usage",
        ],
    )
    context = await browser.new_context(
        locale=locale,
        timezone_id="Africa/Cairo",
        viewport={"width": 1366, "height": 768},
        user_agent=random.choice(_USER_AGENTS),
        extra_http_headers={
            "Accept-Language": "ar-EG,ar;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "DNT": "1",
        },
    )
    await context.add_init_script(_STEALTH_SCRIPT)
    return browser, context


async def _human_scroll(page, steps: int = 8, delay_ms: int = 600):
    """Simulate human scrolling to trigger lazy-load."""
    for _ in range(steps):
        await page.keyboard.press("End")
        await page.wait_for_timeout(delay_ms + int(200 * asyncio.get_event_loop().time() % 1))


# ── Google Images ───────────────────────────────────────────────────────────

async def scrape_google_images(
    query: str,
    max_images: int = 100,
    headless: bool = True,
) -> list[dict]:
    """
    Scrape Google Images for *query*.

    Strategy: intercept all XHR/fetch responses from google.com that contain
    image URL data in their JSON body. Google Images loads image metadata via
    a dynamic JSON endpoint — the full-resolution URLs appear in responses as
    "ou" (original URL) fields inside nested JSON arrays.
    """
    results: list[dict] = []
    seen: set[str] = set()

    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser, context = await _make_browser(pw, headless=headless)
            page = await context.new_page()

            # Intercept responses to capture Google's image data JSON
            async def handle_response(resp):
                try:
                    if "google.com" not in resp.url:
                        return
                    ct = resp.headers.get("content-type", "")
                    if "javascript" not in ct and "json" not in ct and "text" not in ct:
                        return
                    body = await resp.text()
                    # Google embeds original image URLs as "ou":"https://..."
                    for m in re.finditer(r'"ou"\s*:\s*"(https?://[^"]+)"', body):
                        url = m.group(1)
                        if url not in seen and "google" not in url and "gstatic" not in url:
                            seen.add(url)
                            results.append({
                                "image_url": url,
                                "title": "",
                                "tags": [],
                                "source_platform": "google_images",
                                "source_likes": 0, "source_shares": 0, "source_comments": 0,
                                "source_page": f"google:{query}",
                            })
                    # Also look for ru (referrer URL gives domain context)
                except Exception:
                    pass

            page.on("response", handle_response)

            search_url = (
                "https://www.google.com/search?tbm=isch&num=100"
                f"&q={urllib.parse.quote(query)}"
                "&hl=ar&gl=eg"
            )
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2000)
            await _human_scroll(page, steps=10)
            await page.wait_for_timeout(1500)

            # Try clicking "Show more results" if present
            try:
                more_btn = await page.query_selector('input[value*="more"]')
                if more_btn:
                    await more_btn.click()
                    await page.wait_for_timeout(2000)
                    await _human_scroll(page, steps=5)
            except Exception:
                pass

            await browser.close()
    except Exception as exc:
        log.error("Google Images scrape failed for '%s': %s", query, exc)

    log.info("[Google Images] '%s': %d images", query, len(results))
    return results[:max_images]


# ── Bing Images ─────────────────────────────────────────────────────────────

async def scrape_bing_images(
    query: str,
    max_images: int = 100,
    headless: bool = True,
) -> list[dict]:
    """
    Scrape Bing Images for *query*.

    Bing embeds full-resolution image URLs in the page HTML as JSON with
    "murl" (media URL) fields. These survive static parsing.
    """
    results: list[dict] = []
    seen: set[str] = set()

    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser, context = await _make_browser(pw, headless=headless)
            page = await context.new_page()

            search_url = (
                "https://www.bing.com/images/search"
                f"?q={urllib.parse.quote(query)}&form=HDRSC2&first=1"
                "&setlang=ar&cc=EG"
            )
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1500)
            await _human_scroll(page, steps=8)

            content = await page.content()
            for m in re.finditer(r'"murl"\s*:\s*"(https?://[^"]+)"', content):
                url = m.group(1)
                if url not in seen and "bing" not in url and "microsoft" not in url:
                    seen.add(url)
                    results.append({
                        "image_url": url,
                        "title": "",
                        "tags": [],
                        "source_platform": "bing_images",
                        "source_likes": 0, "source_shares": 0, "source_comments": 0,
                        "source_page": f"bing:{query}",
                    })

            await browser.close()
    except Exception as exc:
        log.error("Bing Images scrape failed for '%s': %s", query, exc)

    log.info("[Bing Images] '%s': %d images", query, len(results))
    return results[:max_images]


# ── Pinterest ────────────────────────────────────────────────────────────────

async def scrape_pinterest(
    query: str,
    max_images: int = 100,
    headless: bool = True,
) -> list[dict]:
    """
    Scrape Pinterest search results for *query*.
    Pinterest embeds pin data in a __PWS_INITIAL_PROPS__ JSON script tag.
    """
    results: list[dict] = []
    seen: set[str] = set()

    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser, context = await _make_browser(pw, headless=headless)
            page = await context.new_page()

            search_url = f"https://www.pinterest.com/search/pins/?q={urllib.parse.quote(query)}&rs=typed"
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2000)
            await _human_scroll(page, steps=10, delay_ms=800)

            content = await page.content()

            # Pinterest embeds 736x images in JSON
            for m in re.finditer(r'"url"\s*:\s*"(https://i\.pinimg\.com/[^"]+\.(?:jpg|jpeg|png|gif|webp))"', content):
                url = m.group(1)
                if url not in seen:
                    seen.add(url)
                    # Extract description if nearby
                    results.append({
                        "image_url": url,
                        "title": "",
                        "tags": [],
                        "source_platform": "pinterest",
                        "source_likes": 0, "source_shares": 0, "source_comments": 0,
                        "source_page": f"pinterest:{query}",
                    })

            await browser.close()
    except Exception as exc:
        log.error("Pinterest scrape failed for '%s': %s", query, exc)

    log.info("[Pinterest] '%s': %d images", query, len(results))
    return results[:max_images]


# ── Generic image page ───────────────────────────────────────────────────────

async def scrape_page_images(
    url: str,
    source_platform: str = "web",
    min_size_hint: int = 200,  # ignore tiny images (avatars, icons)
    headless: bool = True,
) -> list[dict]:
    """
    Generic scraper: load *url* in a headless browser and extract all image URLs.
    Filters out images whose URL path suggests icons/thumbnails.
    """
    results: list[dict] = []
    seen: set[str] = set()

    _SKIP_PATTERNS = re.compile(
        r"(favicon|icon|logo|avatar|thumb|tiny|pixel|spacer|spinner|loading|1x1|blank)",
        re.I,
    )

    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser, context = await _make_browser(pw, headless=headless)
            page = await context.new_page()

            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1500)
            await _human_scroll(page, steps=6)

            # Extract all img src and srcset URLs
            img_elements = await page.query_selector_all("img")
            for img in img_elements:
                src = await img.get_attribute("src") or ""
                srcset = await img.get_attribute("srcset") or ""
                data_src = await img.get_attribute("data-src") or ""
                for candidate in [src, data_src] + re.findall(r"(https?://[^\s,]+)", srcset):
                    candidate = candidate.strip()
                    if not candidate.startswith("http"):
                        continue
                    if _SKIP_PATTERNS.search(candidate):
                        continue
                    if not any(candidate.lower().endswith(ext) for ext in
                               (".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif")):
                        # Allow CDN URLs without extension if they look like image endpoints
                        if not re.search(r"(image|photo|media|cdn|img)", candidate, re.I):
                            continue
                    if candidate not in seen:
                        seen.add(candidate)
                        results.append({
                            "image_url": candidate,
                            "title": "",
                            "tags": [],
                            "source_platform": source_platform,
                            "source_likes": 0, "source_shares": 0, "source_comments": 0,
                            "source_page": url,
                        })

            await browser.close()
    except Exception as exc:
        log.error("Page scrape failed for '%s': %s", url, exc)

    log.info("[Page scrape] '%s': %d images", url, len(results))
    return results


# ── Google Custom Search JSON API ────────────────────────────────────────────
# Free tier: 100 queries/day. Get key+cx at console.developers.google.com
# Set GOOGLE_CSE_KEY and GOOGLE_CSE_CX environment variables.

async def scrape_google_cse(
    query: str,
    max_images: int = 50,
    api_key: Optional[str] = None,
    cx: Optional[str] = None,
) -> list[dict]:
    """
    Search images via Google Custom Search JSON API (free, 100 req/day).
    Requires GOOGLE_CSE_KEY and GOOGLE_CSE_CX env vars.
    """
    import os
    key = api_key or os.getenv("GOOGLE_CSE_KEY")
    search_cx = cx or os.getenv("GOOGLE_CSE_CX")
    if not key or not search_cx:
        log.debug("GOOGLE_CSE_KEY or GOOGLE_CSE_CX not set, skipping Google CSE")
        return []

    results = []
    try:
        import urllib.request
        base = "https://www.googleapis.com/customsearch/v1"
        for start in range(1, min(max_images, 100), 10):
            url = (
                f"{base}?key={key}&cx={search_cx}"
                f"&q={urllib.parse.quote(query)}&searchType=image"
                f"&num=10&start={start}&safe=active&gl=eg&hl=ar"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read())
            for item in data.get("items", []):
                img_url = item.get("link")
                if img_url and img_url not in {r["image_url"] for r in results}:
                    results.append({
                        "image_url": img_url,
                        "title": item.get("title", ""),
                        "tags": [],
                        "source_platform": "google_cse",
                        "source_likes": 0, "source_shares": 0, "source_comments": 0,
                        "source_page": item.get("image", {}).get("contextLink", ""),
                    })
            if len(data.get("items", [])) < 10:
                break
    except Exception as exc:
        log.warning("Google CSE failed for '%s': %s", query, exc)

    log.info("[Google CSE] '%s': %d images", query, len(results))
    return results[:max_images]


# ── SerpAPI ──────────────────────────────────────────────────────────────────
# Paid API ($50/month) but most reliable Google Images scraper.
# Set SERPAPI_KEY environment variable.

async def scrape_serpapi(
    query: str,
    max_images: int = 100,
    api_key: Optional[str] = None,
) -> list[dict]:
    """
    Search images via SerpAPI Google Images endpoint.
    Requires SERPAPI_KEY env var.
    """
    import os
    key = api_key or os.getenv("SERPAPI_KEY")
    if not key:
        log.debug("SERPAPI_KEY not set, skipping SerpAPI")
        return []

    results = []
    try:
        import urllib.request
        url = (
            f"https://serpapi.com/search.json"
            f"?engine=google_images&q={urllib.parse.quote(query)}"
            f"&hl=ar&gl=eg&api_key={key}&num=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        for item in data.get("images_results", []):
            img_url = item.get("original")
            if img_url and img_url not in {r["image_url"] for r in results}:
                results.append({
                    "image_url": img_url,
                    "title": item.get("title", ""),
                    "tags": [],
                    "source_platform": "google_images",
                    "source_likes": 0, "source_shares": 0, "source_comments": 0,
                    "source_page": item.get("source", ""),
                })
    except Exception as exc:
        log.warning("SerpAPI failed for '%s': %s", query, exc)

    log.info("[SerpAPI] '%s': %d images", query, len(results))
    return results[:max_images]


# ── High-level meme search ───────────────────────────────────────────────────

_EG_QUERIES = [
    "ميم مصري مضحك",
    "مصر مضحك غلاء اسعار",
    "مصريين ميم حكومة",
    "ميم مصري الكهرباء فاتورة",
    "مصر مضحك يومي",
    "egyptian meme arabic economy funny",
    "مصر ميم مضحك 2024",
]


async def fetch_egyptian_memes(
    max_per_source: int = 100,
    sources: Optional[list[str]] = None,
    headless: bool = True,
) -> list[dict]:
    """
    High-level: fetch Egyptian memes from multiple sources.

    *sources*: list of:
      "google_cse"   — Google Custom Search JSON API (free, needs GOOGLE_CSE_KEY + GOOGLE_CSE_CX)
      "serpapi"      — SerpAPI Google Images (paid, needs SERPAPI_KEY)
      "bing"         — Bing Images via headless browser (works well)
      "pinterest"    — Pinterest via headless browser
      "google"       — Google Images via headless browser (often blocked by CAPTCHA)

    Default: tries google_cse and serpapi first (API-based, reliable),
    then falls back to bing (headless, usually works).
    """
    if sources is None:
        sources = ["google_cse", "serpapi", "bing", "pinterest"]

    all_memes: list[dict] = []
    seen: set[str] = set()

    async def _add(entries: list[dict]) -> None:
        for e in entries:
            url = e.get("image_url", "")
            if url and url not in seen:
                seen.add(url)
                all_memes.append(e)

    tasks = []
    for source in sources:
        for q in _EG_QUERIES:
            if source == "google":
                tasks.append(scrape_google_images(q, max_per_source, headless))
            elif source == "bing":
                tasks.append(scrape_bing_images(q, max_per_source, headless))
            elif source == "pinterest":
                tasks.append(scrape_pinterest(q, max_per_source, headless))
            elif source == "google_cse":
                tasks.append(scrape_google_cse(q, max_per_source))
            elif source == "serpapi":
                tasks.append(scrape_serpapi(q, max_per_source))

    # Run in parallel batches of 3 to avoid rate-limiting
    batch_size = 3
    for i in range(0, len(tasks), batch_size):
        batch_results = await asyncio.gather(*tasks[i:i+batch_size])
        for entries in batch_results:
            await _add(entries)
        await asyncio.sleep(1.5)  # polite delay between batches

    log.info("fetch_egyptian_memes: %d unique images from %s", len(all_memes), sources)
    return all_memes
