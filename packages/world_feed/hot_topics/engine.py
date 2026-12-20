# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Hot Topics Engine — cross-platform merger with localization layers.

Consumes topics from:
  - topic_pool (RSS + GDELT)
  - X feed source (when available)
  - Facebook feed source (when available)

Produces: DailyHotTopics with national / regional / governorate layers.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Optional

from .schema import DailyHotTopics, HotTopic
from ..schema import GOVERNORATES, REGIONS

logger = logging.getLogger(__name__)

_OUTPUT_DIR = pathlib.Path(__file__).parents[3] / "output" / "hot_topics"
_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ── Category keywords (Arabic + English) ─────────────────────────────────────

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "economic":       ["اقتصاد", "أسعار", "تضخم", "جنيه", "دولار", "بنك", "غلاء", "رواتب",
                       "معاش", "بنزين", "سولار", "خبز", "دعم", "موازنة", "بورصة",
                       "economy", "prices", "inflation", "EGP", "USD"],
    "political":      ["حكومة", "وزير", "رئيس", "برلمان", "انتخاب", "سياسة", "معارض",
                       "حزب", "قانون", "دستور", "مجلس", "تعديل", "حبس",
                       "government", "minister", "parliament", "election"],
    "security":       ["أمن", "شرطة", "جيش", "إرهاب", "حادث", "تفجير", "اعتقال",
                       "محاكمة", "سجن", "army", "police", "attack", "arrest"],
    "religious":      ["أزهر", "كنيسة", "فتوى", "رمضان", "عيد", "صلاة", "حج",
                       "بابا", "شيخ", "مفتي", "حلال", "حرام",
                       "mosque", "church", "fatwa", "ramadan"],
    "sports":         ["كرة", "مباراة", "دوري", "أهلي", "زمالك", "منتخب", "هدف",
                       "بطولة", "لاعب", "مدرب", "كأس", "أفريقيا",
                       "football", "match", "league", "goal"],
    "entertainment":  ["فيلم", "مسلسل", "فنان", "أغنية", "مهرجان", "حفلة", "ممثل",
                       "يوتيوب", "تيك توك", "ترند", "سينما", "نتفليكس", "شاهد",
                       "رمضان مسلسل", "عمرو دياب", "تامر حسني", "محمد رمضان",
                       "أحمد حلمي", "هنيدي", "نيللي كريم", "يسرا", "كريم عبد العزيز",
                       "ولاد رزق", "الفيل الأزرق", "كيرة والجن", "أصحاب ولا أعز",
                       "مهرجانات", "ويجز", "حسن شاكوش", "حمو بيكا",
                       "movie", "series", "celebrity", "concert", "netflix", "shahid"],
    "weather":        ["طقس", "حرارة", "أمطار", "عاصفة", "خماسين", "سيول", "برد",
                       "weather", "temperature", "storm", "flood"],
    "social":         ["تعليم", "صحة", "مستشفى", "جامعة", "ثانوية", "مدرسة",
                       "زواج", "طلاق", "تحرش", "حقوق",
                       "education", "health", "university", "school"],
    "tech":           ["تكنولوجيا", "ذكاء اصطناعي", "إنترنت", "تطبيق", "هاتف", "أبل",
                       "AI", "tech", "app", "internet"],
}

# ── Governorate keywords for localization ────────────────────────────────────

_GOV_KEYWORDS: dict[str, list[str]] = {}
for code, info in GOVERNORATES.items():
    _GOV_KEYWORDS[code] = [
        info["name_ar"],
        info["name_en"].lower(),
    ]
# Add common neighborhood/city names within governorates
_GOV_KEYWORDS["cairo"].extend(["مدينة نصر", "المعادي", "الزمالك", "وسط البلد", "مصر الجديدة",
                                "شبرا", "عين شمس", "التجمع", "المقطم", "حلوان"])
_GOV_KEYWORDS["giza"].extend(["الهرم", "فيصل", "الدقي", "المهندسين", "أكتوبر", "الشيخ زايد"])
_GOV_KEYWORDS["alexandria"].extend(["سيدي جابر", "محطة الرمل", "سموحة", "المنتزه", "العجمي", "برج العرب"])
_GOV_KEYWORDS["dakahlia"].extend(["المنصورة", "ميت غمر"])
_GOV_KEYWORDS["sharqia"].extend(["الزقازيق", "العاشر", "بلبيس"])
_GOV_KEYWORDS["gharbia"].extend(["طنطا", "المحلة"])
_GOV_KEYWORDS["beheira"].extend(["دمنهور", "كفر الدوار", "رشيد"])
_GOV_KEYWORDS["minya"].extend(["ملوي", "سمالوط", "أبو قرقاص"])
_GOV_KEYWORDS["asyut"].extend(["أبنوب", "ديروط"])
_GOV_KEYWORDS["sohag"].extend(["أخميم", "جرجا"])
_GOV_KEYWORDS["qena"].extend(["نجع حمادي", "دشنا"])
_GOV_KEYWORDS["luxor"].extend(["الأقصر", "الكرنك"])
_GOV_KEYWORDS["aswan"].extend(["كوم أمبو", "إدفو"])
_GOV_KEYWORDS["fayoum"].extend(["الفيوم", "إطسا"])
_GOV_KEYWORDS["port_said"].extend(["بورسعيد"])
_GOV_KEYWORDS["suez"].extend(["السويس"])
_GOV_KEYWORDS["ismailia"].extend(["الإسماعيلية"])

# ── Valence keywords ─────────────────────────────────────────────────────────

_POSITIVE_WORDS = {"فرح", "فوز", "نجاح", "إنجاز", "بطل", "احتفال", "تراجع الأسعار",
                   "زيادة رواتب", "مبروك", "victory", "win", "celebrate", "success"}
_NEGATIVE_WORDS = {"كارثة", "ارتفاع", "غلاء", "حادث", "وفاة", "اعتقال", "أزمة", "انهيار",
                   "تحرش", "فساد", "crisis", "death", "arrest", "disaster", "flood"}


# ── Demographic relevance keywords ───────────────────────────────────────────

_DEMO_KEYWORDS: dict[str, list[str]] = {
    "lower_income":   ["خبز", "دعم", "بنزين", "سولار", "معاش", "غلاء", "تموين", "بطاقة"],
    "upper_income":   ["ساحل", "سفر", "شاليه", "كمبوند", "بورصة", "استثمار"],
    "youth":          ["ثانوية", "جامعة", "شباب", "تيك توك", "يوتيوب", "وظيفة"],
    "women":          ["تحرش", "طلاق", "أمومة", "نسائي", "ختان"],
    "rural":          ["فلاح", "ري", "محصول", "قمح", "أرز", "حيوان"],
    "christian":      ["كنيسة", "بابا", "مسيحي", "قبطي", "عيد الميلاد"],
    "football_fans":  ["أهلي", "زمالك", "مباراة", "دوري", "كأس"],
}


def _normalize_arabic(text: str) -> str:
    """Normalize Arabic text for matching."""
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text.lower().strip()


def _classify_category(text: str) -> str:
    """Classify a topic into a category based on keyword matching."""
    norm = _normalize_arabic(text)
    scores: dict[str, int] = {}
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in norm or kw.lower() in norm)
        if score > 0:
            scores[cat] = score
    if not scores:
        return "general"
    return max(scores, key=scores.get)


def _classify_valence(text: str) -> str:
    """Classify emotional valence."""
    norm = _normalize_arabic(text)
    pos = sum(1 for w in _POSITIVE_WORDS if w in norm)
    neg = sum(1 for w in _NEGATIVE_WORDS if w in norm)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    if pos > 0 and neg > 0:
        return "mixed"
    return "ambiguous"


def _detect_governorates(text: str) -> list[str]:
    """Detect which governorates are mentioned in topic text."""
    norm = _normalize_arabic(text)
    found = []
    for code, keywords in _GOV_KEYWORDS.items():
        for kw in keywords:
            if _normalize_arabic(kw) in norm:
                found.append(code)
                break
    return found


def _detect_demographics(text: str) -> list[str]:
    """Detect affected demographic segments."""
    norm = _normalize_arabic(text)
    found = []
    for demo, keywords in _DEMO_KEYWORDS.items():
        if any(_normalize_arabic(kw) in norm for kw in keywords):
            found.append(demo)
    return found


def _slugify(text: str) -> str:
    """Generate a URL-safe slug from Arabic text."""
    # Transliterate Arabic → ASCII approximation
    ascii_text = text.encode("ascii", "ignore").decode()
    if not ascii_text.strip():
        # Keep Arabic but remove punctuation
        slug = re.sub(r'[^\w\s-]', '', text)
        slug = re.sub(r'[\s_]+', '_', slug).strip('_')
        return slug[:80] or "topic"
    slug = re.sub(r'[^\w\s-]', '', ascii_text.lower())
    return re.sub(r'[\s_]+', '_', slug).strip('_')[:80]


class HotTopicsEngine:
    """
    Merges topics from all sources, classifies them, and produces
    localized daily hot topics (national/regional/governorate).
    """

    def __init__(self, country: str = "eg"):
        self.country = country

    async def build_daily(
        self,
        target_date: date | None = None,
        use_llm_classification: bool = False,
    ) -> DailyHotTopics:
        """
        Build the daily hot topics from all available sources.

        Args:
            target_date: Date to build for (default: today).
            use_llm_classification: If True, use LLM for better classification.
                                     If False, use keyword-based (faster, free).
        """
        target_date = target_date or date.today()

        # 1. Collect raw topics from all sources
        raw_topics = await self._collect_raw_topics()

        # 2. Deduplicate and merge
        merged = self._deduplicate(raw_topics)

        # 3. Classify each topic
        classified = []
        for topic_data in merged:
            text = f"{topic_data['title']} {topic_data.get('summary', '')}"

            if use_llm_classification and _API_KEY:
                ht = await self._classify_with_llm(topic_data, text)
            else:
                ht = self._classify_with_keywords(topic_data, text)

            classified.append(ht)

        # 4. Split into localization layers
        return self._build_layers(target_date, classified)

    async def _collect_raw_topics(self) -> list[dict]:
        """Collect topics from topic_pool + any additional sources."""
        raw: list[dict] = []

        # Source 1: topic_pool (RSS + GDELT)
        try:
            from packages.topic_pool.pool import get_pool
            pool = get_pool(self.country)
            await pool.refresh()
            for topic in pool.list_topics(limit=100):
                raw.append({
                    "title": topic.title,
                    "summary": topic.summary,
                    "source": topic.source,
                    "language": getattr(topic, "language", "ar"),
                    "tags": topic.tags,
                    "relevance_score": topic.relevance_score,
                    "platform": "rss" if "rss" in topic.source else "gdelt",
                })
        except Exception as exc:
            logger.warning("topic_pool collection failed: %s", exc)

        # Source 2: X feed (when source module exists)
        try:
            from ..sources.x_feed import fetch_x_trending
            x_topics = await fetch_x_trending(self.country)
            for xt in x_topics:
                raw.append({
                    "title": xt["title"],
                    "summary": xt.get("summary", ""),
                    "source": "x",
                    "tags": xt.get("tags", []),
                    "relevance_score": xt.get("relevance_score", 0.5),
                    "platform": "x",
                    "platform_data": xt.get("metrics", {}),
                    "governorates": xt.get("governorates", []),
                })
        except ImportError:
            logger.debug("X feed source not yet available")
        except Exception as exc:
            logger.warning("X feed collection failed: %s", exc)

        # Source 3: Facebook feed (when source module exists)
        try:
            from ..sources.facebook_feed import fetch_facebook_trending
            fb_topics = await fetch_facebook_trending(self.country)
            for ft in fb_topics:
                raw.append({
                    "title": ft["title"],
                    "summary": ft.get("summary", ""),
                    "source": "facebook",
                    "tags": ft.get("tags", []),
                    "relevance_score": ft.get("relevance_score", 0.5),
                    "platform": "facebook",
                    "platform_data": ft.get("metrics", {}),
                    "governorates": ft.get("governorates", []),
                })
        except ImportError:
            logger.debug("Facebook feed source not yet available")
        except Exception as exc:
            logger.warning("Facebook feed collection failed: %s", exc)

        # Source 4: Trends24 Egypt (real-time Twitter/X trending)
        try:
            from ..sources.trends24 import fetch_egypt_trends
            trends = await fetch_egypt_trends()
            for t in trends:
                topic = t["topic"]
                # Clean hashtag for display
                display = topic.lstrip("#").replace("_", " ")
                raw.append({
                    "title": display,
                    "summary": f"ترند على تويتر: {topic}",
                    "source": "trends24",
                    "tags": [],
                    "relevance_score": 0.7,
                    "platform": "x",
                })
        except Exception as exc:
            logger.debug("trends24 collection failed: %s", exc)

        # Source 5: ElFann entertainment news
        try:
            from ..sources.elfann import fetch_elfann_news
            elfann = await fetch_elfann_news(max_results=15)
            for e in elfann:
                raw.append({
                    "title": e["title"],
                    "summary": e.get("snippet", ""),
                    "source": "elfann",
                    "tags": ["entertainment"],
                    "relevance_score": 0.6,
                    "platform": "elfann",
                })
        except Exception as exc:
            logger.debug("elfann collection failed: %s", exc)

        logger.info("Collected %d raw topics from all sources", len(raw))
        return raw

    def _deduplicate(self, raw: list[dict]) -> list[dict]:
        """
        Merge topics about the same subject across platforms.
        Uses normalized title matching (future: semantic similarity).
        """
        clusters: dict[str, dict] = {}

        for item in raw:
            norm_title = _normalize_arabic(item["title"])
            # Simple key: first 40 chars normalized
            key = norm_title[:40]

            if key in clusters:
                existing = clusters[key]
                # Merge platform data
                platform = item.get("platform", "unknown")
                if platform not in existing.get("platforms", {}):
                    existing.setdefault("platforms", {})[platform] = item.get("platform_data", {})
                # Keep higher relevance
                existing["relevance_score"] = max(
                    existing.get("relevance_score", 0),
                    item.get("relevance_score", 0)
                )
                # Merge governorates
                existing.setdefault("governorates", []).extend(item.get("governorates", []))
                existing["sources"] = existing.get("sources", []) + [item["source"]]
            else:
                clusters[key] = {
                    **item,
                    "platforms": {item.get("platform", "unknown"): item.get("platform_data", {})},
                    "sources": [item["source"]],
                }

        return list(clusters.values())

    def _classify_with_keywords(self, topic_data: dict, text: str) -> HotTopic:
        """Fast keyword-based classification (no LLM cost)."""
        govs = list(set(topic_data.get("governorates", []) + _detect_governorates(text)))

        title = topic_data["title"]
        lang = topic_data.get("language", "ar")
        is_arabic = any(c > '\u0600' for c in title)
        title_ar = title if (lang == "ar" or is_arabic) else ""
        title_en = title if (lang == "en" and not is_arabic) else ""

        return HotTopic(
            slug=_slugify(title),
            title_ar=title_ar,
            title_en=title_en,
            summary=topic_data.get("summary", ""),
            category=_classify_category(text),
            emotional_valence=_classify_valence(text),
            intensity=min(topic_data.get("relevance_score", 0.5), 1.0),
            lifecycle="emerging",
            platforms=topic_data.get("platforms", {}),
            affected_demographics=_detect_demographics(text),
            governorates=govs,
            sources=topic_data.get("sources", []),
        )

    async def _classify_with_llm(self, topic_data: dict, text: str) -> HotTopic:
        """LLM-based classification for higher accuracy."""
        try:
            import litellm

            categories = list(_CATEGORY_KEYWORDS.keys())
            prompt = (
                f"Classify this Egyptian news topic:\n"
                f"Title: {topic_data['title']}\n"
                f"Summary: {topic_data.get('summary', '')[:200]}\n\n"
                f"Return JSON with:\n"
                f"- category: one of {categories}\n"
                f"- valence: positive/negative/ambiguous/mixed\n"
                f"- intensity: 0.0-1.0 (local noise to national crisis)\n"
                f"- affected_demographics: list of segments\n"
                f"- governorates: list of Egyptian governorate codes if localized\n"
                f"- summary_ar: 1-sentence Arabic summary\n"
                f"Reply ONLY with the JSON object."
            )

            resp = await litellm.acompletion(
                model="claude-haiku-4-5-20251001",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
                api_key=_API_KEY,
            )
            result_text = (resp.choices[0].message.content or "").strip()
            # Parse JSON from response
            result = json.loads(result_text)

            govs = list(set(
                topic_data.get("governorates", []) +
                result.get("governorates", []) +
                _detect_governorates(text)
            ))

            title = topic_data["title"]
            lang = topic_data.get("language", "ar")
            is_arabic = any(c > '\u0600' for c in title)

            return HotTopic(
                slug=_slugify(title),
                title_ar=result.get("title_ar", title if (lang == "ar" or is_arabic) else ""),
                title_en=result.get("title_en", title if (lang == "en" and not is_arabic) else ""),
                summary=result.get("summary_ar", topic_data.get("summary", "")),
                category=result.get("category", "general"),
                emotional_valence=result.get("valence", "ambiguous"),
                intensity=float(result.get("intensity", 0.5)),
                lifecycle="emerging",
                platforms=topic_data.get("platforms", {}),
                affected_demographics=result.get("affected_demographics", []),
                governorates=govs,
                sources=topic_data.get("sources", []),
            )
        except Exception as exc:
            logger.warning("LLM classification failed, falling back to keywords: %s", exc)
            return self._classify_with_keywords(topic_data, text)

    def _build_layers(self, target_date: date, topics: list[HotTopic]) -> DailyHotTopics:
        """Split classified topics into national / regional / governorate layers."""

        # Sort by cross-platform reach + intensity
        topics.sort(key=lambda t: t.cross_platform_reach + t.intensity, reverse=True)

        # National: top 20 topics with highest reach (regardless of locality)
        national = topics[:20]

        # Regional: topics that mention governorates within each region
        regional: dict[str, list[HotTopic]] = {}
        for region_name, gov_codes in REGIONS.items():
            region_topics = [
                t for t in topics
                if any(g in gov_codes for g in t.governorates)
            ]
            # Also include national topics that affect this region's demographics
            for t in national:
                if t not in region_topics:
                    region_topics.append(t)
            # Sort and take top 10
            region_topics.sort(key=lambda t: t.cross_platform_reach + t.intensity, reverse=True)
            regional[region_name] = region_topics[:10]

        # Governorate: topics mentioning specific governorate
        governorate: dict[str, list[HotTopic]] = {}
        for gov_code in GOVERNORATES:
            gov_topics = [t for t in topics if gov_code in t.governorates]
            # Find which region this gov belongs to
            gov_region = GOVERNORATES[gov_code]["region"]
            # Backfill with regional topics if < 5
            if len(gov_topics) < 5 and gov_region in regional:
                for rt in regional[gov_region]:
                    if rt not in gov_topics:
                        gov_topics.append(rt)
                    if len(gov_topics) >= 5:
                        break
            gov_topics.sort(key=lambda t: t.cross_platform_reach + t.intensity, reverse=True)
            governorate[gov_code] = gov_topics[:5]

        # Tag each topic with its region
        for t in national:
            t.region = "national"
        for region_name, region_topics in regional.items():
            for t in region_topics:
                if not t.region:
                    t.region = region_name

        return DailyHotTopics(
            date=target_date.isoformat(),
            national=national,
            regional=regional,
            governorate=governorate,
        )

    async def build_and_save(self, target_date: date | None = None) -> pathlib.Path:
        """Build hot topics and save to output/hot_topics/YYYY-MM-DD.json."""
        target_date = target_date or date.today()
        result = await self.build_daily(target_date)

        _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _OUTPUT_DIR / f"{target_date.isoformat()}.json"

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

        logger.info("Saved hot topics to %s (%d national, %d regions, %d governorates)",
                     out_path, len(result.national), len(result.regional), len(result.governorate))
        return out_path
