# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ElFann.com entertainment news scraper.

elfann.com blocks direct access (403) but content is indexed by search engines.
Strategy: search DDG for "site:elfann.com" to get latest headlines.

Called by the daily world feed as the entertainment/celebrity news source.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_HTML_TAG = re.compile(r'<[^>]+>')
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


async def fetch_elfann_news(max_results: int = 20) -> list[dict]:
    """
    Fetch latest entertainment news from elfann.com via DDG search.

    Returns list of {title, snippet, url} dicts.
    """
    import httpx

    queries = [
        "site:elfann.com مصر فن",
        "site:elfann.com مسلسلات",
        "site:elfann.com فنان مصري",
    ]

    all_results: list[dict] = []
    seen: set[str] = set()

    async with httpx.AsyncClient(timeout=10.0) as client:
        for query in queries:
            try:
                resp = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": query},
                    headers={"User-Agent": _UA},
                )
                if resp.status_code != 200:
                    continue

                titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
                snippets = re.findall(r'class="result__snippet">(.*?)</(?:a|span)', resp.text, re.DOTALL)

                for i in range(min(len(titles), 10)):
                    title = _HTML_TAG.sub('', titles[i]).strip()
                    snippet = _HTML_TAG.sub('', snippets[i]).strip() if i < len(snippets) else ""

                    # Skip generic pages
                    if any(skip in title for skip in ["Elfann News -", "أخبار الفن وأهل", "الأبراج"]):
                        continue

                    if title and title not in seen:
                        seen.add(title)
                        all_results.append({
                            "title": title[:200],
                            "snippet": snippet[:300],
                            "source": "elfann",
                            "category": "entertainment",
                        })

            except Exception as exc:
                logger.debug("elfann DDG query failed: %s", exc)

    logger.info("elfann: %d entertainment headlines", len(all_results))
    return all_results[:max_results]
