# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Live web search + page content extraction.

Searches DDG for the topic, then fetches the top result page to extract
actual content (series names, match scores, prices) — not just page titles.

This prevents personas from seeing "القائمة الكاملة لمسلسلات رمضان 2026"
and then inventing series names because they don't know what's on the list.
"""
from __future__ import annotations

import logging
import re
import urllib.parse

logger = logging.getLogger(__name__)

_HTML_TAG = re.compile(r'<[^>]+>')
_WHITESPACE = re.compile(r'\s+')
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search DDG, then fetch top result pages to extract real content.

    Returns list of {title, snippet, url, page_content} dicts.
    page_content has the actual Arabic text from the page.
    """
    import httpx

    results: list[dict] = []
    top_urls: list[str] = []

    # Step 1: DDG search
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": _UA},
            )
            if resp.status_code == 200:
                titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
                snippets = re.findall(r'class="result__snippet">(.*?)</(?:a|span)', resp.text, re.DOTALL)
                urls = re.findall(r'class="result__a"[^>]*href="([^"]+)"', resp.text)

                for i in range(min(len(titles), max_results)):
                    title = _HTML_TAG.sub('', titles[i]).strip()
                    snippet = _HTML_TAG.sub('', snippets[i]).strip() if i < len(snippets) else ""
                    url = urls[i] if i < len(urls) else ""
                    if "uddg=" in url:
                        url = urllib.parse.unquote(url.split("uddg=")[1].split("&")[0])
                    if title:
                        results.append({"title": title[:200], "snippet": snippet[:300], "url": url, "page_content": []})
                        if url and url.startswith("http"):
                            top_urls.append((len(results) - 1, url))
    except Exception as exc:
        logger.debug("DDG search failed: %s", exc)

    # Step 2: Fetch top 2 result pages for actual content
    if top_urls:
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                for idx, url in top_urls[:3]:  # fetch top 3 pages for broader content
                    try:
                        page = await client.get(url, headers={"User-Agent": _UA})
                        if page.status_code != 200:
                            continue

                        content = _extract_page_content(page.text)
                        if content and idx < len(results):
                            results[idx]["page_content"] = content
                    except Exception:
                        continue
        except Exception:
            pass

    return results


def _extract_page_content(html: str) -> list[str]:
    """Extract meaningful Arabic text from a page — list items, headings, paragraphs."""
    texts: list[str] = []
    seen: set[str] = set()

    # Skip navigation/footer/menu patterns
    skip_patterns = [
        "سياسة الخصوصية", "اتصل بنا", "من نحن", "جميع الحقوق",
        "تسجيل الدخول", "اشترك", "تابعنا على", "المزيد من",
        "مشاهير العالم", "أناقة", "أزياء", "جمال شعر", "مجوهرات",
        "إطلالات المشاهير", "عائلات ملكية", "سينما وتلفزيون",
        "عبايات", "إيرادات السينما", "دليل القنوات", "ملخص القنوات",
        "احجز تذكرتك", "الكل أعمال", "تصنيف قوائم", "حصاد عام",
        "غير كلمة المرور", "مهرجانات وجوائز", "تقييمك", "نجمة",
        "نجوم", "تصفح جميع", "اكتب الكلمات", "كلمات رئيسية",
    ]

    # Priority 1: Paragraphs (article body — highest signal)
    for p in re.findall(r'<p[^>]*>(.*?)</p>', html, re.DOTALL):
        clean = _HTML_TAG.sub('', p).strip()
        clean = _WHITESPACE.sub(' ', clean)
        if _is_useful_arabic(clean, skip_patterns) and clean not in seen:
            seen.add(clean)
            texts.append(clean[:300])

    # Priority 2: Headings h2-h4 (section titles in articles)
    for h in re.findall(r'<h[2-4][^>]*>(.*?)</h[2-4]>', html, re.DOTALL):
        clean = _HTML_TAG.sub('', h).strip()
        clean = _WHITESPACE.sub(' ', clean)
        if _is_useful_arabic(clean, skip_patterns) and clean not in seen:
            seen.add(clean)
            texts.append(clean[:200])

    # Priority 3: Bold/strong (names, titles within articles)
    for b in re.findall(r'<(?:b|strong)[^>]*>(.*?)</(?:b|strong)>', html, re.DOTALL):
        clean = _HTML_TAG.sub('', b).strip()
        if 5 < len(clean) < 100 and any('\u0600' <= c <= '\u06FF' for c in clean) and clean not in seen:
            seen.add(clean)
            texts.append(clean)

    # Priority 4: List items — only if they're long enough to be content (not nav)
    for li in re.findall(r'<li[^>]*>(.*?)</li>', html, re.DOTALL):
        clean = _HTML_TAG.sub('', li).strip()
        clean = _WHITESPACE.sub(' ', clean)
        # Require 5+ words to filter out nav menus
        if len(clean.split()) >= 5 and _is_useful_arabic(clean, skip_patterns) and clean not in seen:
            seen.add(clean)
            texts.append(clean[:200])

    return texts[:30]  # cap to avoid huge context


def _is_useful_arabic(text: str, skip_patterns: list[str]) -> bool:
    """Filter for useful Arabic content — not nav, not too short, has substance."""
    if len(text) < 15 or len(text) > 500:
        return False
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    if arabic_chars < 8:
        return False
    if any(s in text for s in skip_patterns):
        return False
    # Must have at least 3 words (nav items tend to be 1-2 words)
    if len(text.split()) < 3:
        return False
    return True


async def search_for_persona(topic: str, max_results: int = 5) -> str:
    """
    Search web and extract real content for persona prompts.

    Returns actual facts (series names, scores, prices) — not just page titles.
    """
    if not topic or len(topic) < 3:
        return ""

    query = topic
    if "مصر" not in topic and "مصري" not in topic and "egypt" not in topic.lower():
        query = f"{topic} مصر مصرية"

    results = await web_search(query, max_results=max_results)
    if not results:
        return ""

    lines = ["من النت:"]

    # First: any page content we extracted (the real value)
    page_items = []
    for r in results:
        for text in r.get("page_content", []):
            if text and len(text) > 10:
                page_items.append(text)

    if page_items:
        # Prefer shorter items (names, titles) over long descriptions
        short_items = [i for i in page_items if len(i) < 60]
        long_items = [i for i in page_items if len(i) >= 60]
        # Mix: up to 6 short (names) + 3 long (descriptions)
        selected = short_items[:6] + long_items[:3]
        for item in selected[:8]:
            if len(item) > 100:
                item = item[:100].rsplit(" ", 1)[0]
            lines.append(f"  - {item}")
    else:
        # Fallback to search result titles
        for r in results[:5]:
            title = r.get("title", "")
            if title:
                if len(title) > 80:
                    title = title[:80].rsplit(" ", 1)[0]
                lines.append(f"  - {title}")

    return "\n".join(lines) if len(lines) > 1 else ""
