# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
CMCRepository: Consumer Market Context — country-level product market data.

Provides grounding data that WSS doesn't cover: which brands are popular,
product penetration rates, affordability signals, and cultural entertainment
preferences. This prevents the LLM from falling back on generic stereotypes
(e.g. "Hyundai is #1 in Egypt" when Nissan actually leads).

Data is stored in per-country YAML fixtures under fixtures/.
Topic matching uses keyword sets so only relevant categories are injected.

Usage:
    repo = CMCRepository()
    context = repo.get_context("EG", survey_keywords=["car", "vehicle", "brand"])
    # Returns a formatted string block ready for prompt injection.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Keyword sets that trigger each category being included in the prompt.
# Generalises across any country — the fixture file decides what's in each category.
_CATEGORY_TRIGGERS: dict[str, list[str]] = {
    "automobiles": [
        "car", "vehicle", "auto", "brand", "drive", "transport", "motor",
        "sedan", "suv", "truck", "lada", "hyundai", "chery", "nissan",
        "kia", "toyota", "chevrolet", "petrol", "fuel", "road",
    ],
    "consumer_finance": [
        "finance", "loan", "credit", "instalment", "installment", "bnpl",
        "buy now", "pay later", "bank", "debt", "borrow", "interest",
        "riba", "valu", "contact", "sympl", "souhoola", "aman",
    ],
    "mobile_tech": [
        "phone", "mobile", "smartphone", "app", "internet", "data",
        "samsung", "xiaomi", "iphone", "huawei", "oppo",
        "facebook", "tiktok", "whatsapp", "youtube", "instagram",
        "twitter", "social", "media", "platform", "تطبيق", "موبايل",
        "فيسبوك", "واتساب", "يوتيوب", "تيك",
    ],
    "entertainment": [
        "music", "sport", "football", "soccer", "entertainment", "artist",
        "singer", "film", "movie", "series", "tv", "show", "media",
        "leisure", "hobby", "cultural",
    ],
    "retail_fmcg": [
        "shop", "shopping", "grocery", "supermarket", "food", "consumer",
        "product", "brand", "price", "afford", "spend", "buy",
    ],
}


class CMCRepository:
    """Loads country market context fixtures and returns prompt-ready text."""

    def __init__(self, fixtures_dir: Optional[Path] = None):
        self._dir = fixtures_dir or _FIXTURES_DIR
        self._cache: dict[str, dict] = {}

    def _load(self, country_iso: str) -> Optional[dict]:
        key = country_iso.upper()
        if key in self._cache:
            return self._cache[key]
        path = self._dir / f"{key.lower()}.yaml"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
            self._cache[key] = data
            return data
        except Exception as exc:
            logger.warning("CMC: failed to load fixture for %s: %s", key, exc)
            return None

    def _matched_categories(self, survey_keywords: list[str]) -> set[str]:
        """Return category names triggered by the given keyword list."""
        kw_lower = {w.lower() for w in survey_keywords}
        matched: set[str] = set()
        for category, triggers in _CATEGORY_TRIGGERS.items():
            if kw_lower & set(triggers):
                matched.add(category)
        return matched

    def get_context(
        self,
        country_iso: str,
        survey_keywords: Optional[list[str]] = None,
        include_all: bool = False,
    ) -> str:
        """
        Return a formatted market context block for the given country.

        survey_keywords: words extracted from the survey title/description/questions.
            Only categories relevant to those keywords are included, to keep the
            prompt focused. Pass include_all=True to include everything.

        Returns empty string if no fixture exists or nothing relevant matched.
        """
        data = self._load(country_iso)
        if not data:
            return ""

        country_name = data.get("country_name", country_iso)
        categories = data.get("categories", {})
        if not categories:
            return ""

        if include_all:
            active_cats = set(categories.keys())
        else:
            kw = survey_keywords or []
            active_cats = self._matched_categories(kw)
            # Always include entertainment if it's in the fixture — adds cultural texture
            if "entertainment" in categories:
                active_cats.add("entertainment")

        lines: list[str] = [f"Consumer market context — {country_name}:"]
        any_content = False

        for cat_key in sorted(active_cats):
            cat = categories.get(cat_key)
            if not cat:
                continue
            label = cat.get("label", cat_key.replace("_", " ").title())
            lines.append(f"\n  {label}:")
            any_content = True

            # Top brands / products
            if top_brands := cat.get("top_brands_by_sales") or cat.get("top_brands"):
                lines.append(f"    Top brands: {', '.join(str(b) for b in top_brands[:5])}")

            # Market share entries [{brand, share_pct}]
            if shares := cat.get("market_shares"):
                share_strs = [f"{s['brand']} {s['share_pct']}%" for s in shares[:4]]
                lines.append(f"    Market shares: {', '.join(share_strs)}")

            # Penetration
            if pen := cat.get("penetration_pct"):
                lines.append(f"    Population penetration: {pen:.1f}%")

            # Affordability signal
            if months := cat.get("months_income_to_buy"):
                lines.append(f"    Affordability: ~{months:.0f} months of median income to purchase")

            # Key providers / players
            if providers := cat.get("top_providers"):
                lines.append(f"    Key players: {', '.join(str(p) for p in providers[:5])}")

            # Interest/cost context
            if rate := cat.get("avg_interest_rate_pct"):
                lines.append(f"    Avg interest rate: {rate:.0f}%")

            # Cultural/entertainment specific fields
            if sports := cat.get("popular_sports"):
                lines.append(f"    Popular sports: {', '.join(sports[:4])}")
            if leagues := cat.get("followed_leagues"):
                lines.append(f"    Followed leagues/teams: {', '.join(leagues[:4])}")
            if artists := cat.get("popular_artists"):
                lines.append(f"    Popular artists/musicians: {', '.join(artists[:6])}")
            if genres := cat.get("popular_music_genres"):
                lines.append(f"    Music genres: {', '.join(genres[:4])}")
            if platforms := cat.get("popular_platforms"):
                lines.append(f"    Platforms/media: {', '.join(platforms[:4])}")

            # Free-form notes
            if notes := cat.get("notes"):
                lines.append(f"    Note: {notes}")

        if not any_content:
            return ""

        return "\n".join(lines)

    def extract_survey_keywords(
        self,
        survey_title: str = "",
        survey_description: str = "",
        question_texts: Optional[list[str]] = None,
    ) -> list[str]:
        """Extract a flat list of lowercase words from survey metadata for topic matching."""
        combined = f"{survey_title} {survey_description} {' '.join(question_texts or [])}"
        return [w.lower().strip(".,?!\"'()") for w in combined.split() if len(w) > 2]
