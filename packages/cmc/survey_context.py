# SPDX-License-Identifier: AGPL-3.0-or-later
"""
SurveyMarketContext: enriches survey prompts with relevant, current market data.

Combines:
  1. CMC fixture data (static, validated — brand rankings, market shares, etc.)
  2. Live web search (dynamic — latest news, prices, sentiment shifts)

This solves the core LLM training-data-lag problem: personas defaulting to
outdated brand perceptions because the model doesn't know current market state.

Usage:
    ctx = SurveyMarketContext(country="EG")
    block = await ctx.build(
        survey_title="Car Brand Preferences",
        questions=["Which brand would you buy?", "What matters most?"],
    )
    # Returns a formatted string ready for prompt injection
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from .repository import CMCRepository

log = logging.getLogger(__name__)


class SurveyMarketContext:
    """
    Builds a grounding context block for survey prompts.

    Steps:
      1. Extract keywords from survey title + questions
      2. Load matching CMC categories from fixture
      3. Run live web searches for current data
      4. Merge into a single prompt block
    """

    def __init__(self, country: str = "EG"):
        self.country = country.upper()
        self._cmc = CMCRepository()

    async def build(
        self,
        survey_title: str = "",
        survey_description: str = "",
        questions: Optional[list[str]] = None,
        max_web_results: int = 5,
    ) -> str:
        """
        Build the full market context block.

        Returns a formatted string for injection into survey system prompts.
        """
        questions = questions or []

        # Step 1: extract keywords (still useful for CMC category filtering)
        keywords = self._cmc.extract_survey_keywords(
            survey_title=survey_title,
            survey_description=survey_description,
            question_texts=questions,
        )
        log.info("SurveyMarketContext: %d keywords extracted from survey", len(keywords))

        # Step 2: CMC fixture context — include all if keywords don't match anything
        cmc_block = self._cmc.get_context(self.country, survey_keywords=keywords)
        if not cmc_block:
            # Fallback: include all categories rather than nothing
            cmc_block = self._cmc.get_context(self.country, include_all=True)

        # Step 3: live web search — ALWAYS search using the actual question + options
        web_block = await self._fetch_live_context(survey_title, keywords, max_web_results, questions)

        # Step 4: merge
        parts = []
        if cmc_block:
            parts.append(f"═══ CURRENT MARKET DATA (verified) ═══\n{cmc_block}")
        if web_block:
            parts.append(f"═══ LATEST NEWS & TRENDS (live) ═══\n{web_block}")

        if not parts:
            return ""

        header = (
            "IMPORTANT: The following is REAL, CURRENT market data for Egypt. "
            "Your opinions about brands, prices, and popularity should be informed by "
            "this data — not by outdated assumptions. A persona who says 'Chinese cars "
            "are bad' when Chery is actually the #2 brand in Egypt is not being realistic."
        )
        return f"{header}\n\n" + "\n\n".join(parts)

    async def _fetch_live_context(
        self,
        survey_title: str,
        keywords: list[str],
        max_results: int,
        questions: list[str] = None,
    ) -> str:
        """Run web searches relevant to the survey topic and return formatted results."""
        # Build search queries from survey topic + actual questions
        queries = self._build_search_queries(survey_title, keywords, questions or [])
        if not queries:
            return ""

        try:
            from packages.world_corpus.retrieval.web_search import web_search
        except ImportError:
            log.warning("web_search not available — skipping live context")
            return ""

        all_results = []
        for query in queries[:3]:  # max 3 searches to control cost/time
            try:
                results = await web_search(query, max_results=max_results)
                all_results.extend(results)
            except Exception as exc:
                log.warning("Web search failed for '%s': %s", query, exc)

        if not all_results:
            return ""

        # Format results
        lines = []
        seen = set()
        for r in all_results:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            content = r.get("page_content", "")

            # Deduplicate
            key = title[:50]
            if key in seen:
                continue
            seen.add(key)

            if content and len(content) > len(snippet):
                lines.append(f"  - {title}: {content[:300]}")
            elif snippet:
                lines.append(f"  - {title}: {snippet[:200]}")

        return "\n".join(lines[:10]) if lines else ""

    def _build_search_queries(self, survey_title: str, keywords: list[str], questions: list[str] = None) -> list[str]:
        """
        Build search queries from survey content.

        Always generates at least one query from the actual poll question/title.
        No keyword-gating — every poll gets live context.
        """
        queries = []
        country_name = "Egypt" if self.country == "EG" else self.country

        # Primary: survey title/question + country + year — ALWAYS
        if survey_title:
            queries.append(f"{survey_title} {country_name} 2025 2026")

        # Use actual poll options/questions as search terms
        for q in (questions or []):
            # Take first 60 chars of each option/question as a search hint
            clean = q.strip()[:60]
            if len(clean) > 5:
                queries.append(f"{clean} مصر Egypt 2025")

        # Deduplicate and limit
        seen = set()
        unique = []
        for q in queries:
            if q not in seen:
                seen.add(q)
                unique.append(q)
        return unique[:3]
