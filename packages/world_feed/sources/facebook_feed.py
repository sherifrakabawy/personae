# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Facebook feed source — trending posts by segment + regional groups.

Backends (in priority order):
  1. Meta Content Library API (requires approved research access)
  2. Apify Facebook scraper (requires APIFY_API_TOKEN)
  3. CrowdTangle API (sunset 2024, kept as fallback structure)

Segments tracked:
  - Football (الأهلي، الزمالك، المنتخب)
  - Celebrity / Entertainment (عمرو دياب، محمد رمضان، مسلسلات)
  - News pages (يوم٧، المصري اليوم، صدى البلد)
  - Religion (الأزهر، دار الإفتاء، الكنيسة)
  - Politics / Opinion (public figures, satirical pages)

Regional groups tracked per governorate:
  - أخبار + governorate name pages
  - Local complaint / community groups
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

_APIFY_TOKEN = os.environ.get("APIFY_API_TOKEN", "")

# ── Pages to track by segment ───────────────────────────────────────────────

SEGMENT_PAGES: dict[str, list[dict]] = {
    "football": [
        {"name": "Al Ahly SC",           "page_id": "AlAhlySC",         "name_ar": "النادي الأهلي"},
        {"name": "Zamalek SC",           "page_id": "ZSCOfficial",      "name_ar": "نادي الزمالك"},
        {"name": "Pyramids FC",          "page_id": "PyramidsFCEgypt",  "name_ar": "بيراميدز"},
        {"name": "Egyptian FA",          "page_id": "EFA.Egypt",        "name_ar": "اتحاد الكرة"},
        {"name": "FilGoal",              "page_id": "FilGoal",          "name_ar": "في الجول"},
        {"name": "KooraOnline",          "page_id": "kaborafm",         "name_ar": "كورة أونلاين"},
    ],
    "celebrity": [
        {"name": "Amr Diab",             "page_id": "AmrDiab",          "name_ar": "عمرو دياب"},
        {"name": "Mohamed Ramadan",      "page_id": "MohamedRamadanOfficial", "name_ar": "محمد رمضان"},
        {"name": "Tamer Hosny",          "page_id": "TamerHosny",       "name_ar": "تامر حسني"},
        {"name": "Ahmed Helmy",          "page_id": "AhmedHelmyOfficial","name_ar": "أحمد حلمي"},
        {"name": "Mona El Shazly",       "page_id": "MonaElShazly.Official", "name_ar": "منى الشاذلي"},
    ],
    "news": [
        {"name": "Youm7",                "page_id": "Youm7",            "name_ar": "اليوم السابع"},
        {"name": "Al-Masry Al-Youm",     "page_id": "alabortel3ela",    "name_ar": "المصري اليوم"},
        {"name": "Sada ElBalad",         "page_id": "sadabortel3ela",   "name_ar": "صدى البلد"},
        {"name": "Masrawy",              "page_id": "masabortel3elay",  "name_ar": "مصراوي"},
        {"name": "Al-Ahram",             "page_id": "ahabortel3elaonline", "name_ar": "الأهرام"},
        {"name": "BBC Arabic",           "page_id": "BBCArabic",        "name_ar": "بي بي سي عربي"},
    ],
    "religion": [
        {"name": "Al-Azhar",             "page_id": "AlAzhar.Alsharif", "name_ar": "الأزهر الشريف"},
        {"name": "Dar Al Ifta",          "page_id": "EgyptDarAlIfworka","name_ar": "دار الإفتاء المصرية"},
        {"name": "Pope Tawadros II",     "page_id": "PopeTawadros",     "name_ar": "البابا تواضروس"},
        {"name": "Amr Khaled",           "page_id": "AmrKhaled",        "name_ar": "عمرو خالد"},
    ],
    "politics": [
        {"name": "Egyptian Streets",     "page_id": "EgyptianStreets",  "name_ar": "شوارع مصر"},
        {"name": "Asa7be Sarcasm",       "page_id": "Asa7beSarcasm",    "name_ar": "أصاحبي ساركازم"},
    ],
    "entertainment": [
        {"name": "ElCinema",             "page_id": "elcinema.com",     "name_ar": "السينما.كوم"},
        {"name": "Filfan",               "page_id": "Filfan",           "name_ar": "فيلفان"},
        {"name": "ET بالعربي",           "page_id": "ETbilarabi",       "name_ar": "إي تي بالعربي"},
        {"name": "Cairo Show",           "page_id": "TheCairoShow",     "name_ar": "كايرو شو"},
        {"name": "Netflix MENA",         "page_id": "NetflixMENA",      "name_ar": "نتفليكس"},
        {"name": "Shahid",               "page_id": "ShahidVOD",        "name_ar": "شاهد"},
        {"name": "Ahmed Helmy",          "page_id": "AhmedHelmyOfficial","name_ar": "أحمد حلمي"},
        {"name": "Mohamed Henedy",       "page_id": "MHenedy",          "name_ar": "محمد هنيدي"},
        {"name": "Nelly Karim",          "page_id": "NellyKarimOfficial","name_ar": "نيللي كريم"},
        {"name": "Yousra",               "page_id": "YousraOfficial",   "name_ar": "يسرا"},
        {"name": "Karim Abdel Aziz",     "page_id": "KarimAbdelAzizOfficial", "name_ar": "كريم عبد العزيز"},
    ],
}

# Regional Facebook groups / pages (per governorate)
REGIONAL_PAGES: dict[str, list[dict]] = {
    "cairo":      [
        {"name": "اخبار القاهرة",       "page_id": "CairoNewsEG"},
        {"name": "شكاوي القاهرة",       "page_id": "CairoComplaints"},
    ],
    "alexandria": [
        {"name": "اسكندرية بتتكلم",     "page_id": "AlexTalks"},
        {"name": "اخبار الاسكندرية",    "page_id": "AlexNewsEG"},
    ],
    "dakahlia":   [
        {"name": "اخبار الدقهلية",      "page_id": "DakahliaNews"},
        {"name": "المنصورة اليوم",      "page_id": "MansouraToday"},
    ],
    "sharqia":    [
        {"name": "اخبار الشرقية",       "page_id": "SharqiaNews"},
        {"name": "الزقازيق اليوم",      "page_id": "ZagazigToday"},
    ],
    "gharbia":    [
        {"name": "اخبار الغربية",       "page_id": "GharbiaNews"},
        {"name": "طنطا اليوم",          "page_id": "TantaToday"},
    ],
    "minya":      [
        {"name": "اخبار المنيا",        "page_id": "MinyaNews"},
    ],
    "asyut":      [
        {"name": "اخبار أسيوط",         "page_id": "AsyutNews"},
    ],
    "sohag":      [
        {"name": "اخبار سوهاج",         "page_id": "SohagNews"},
    ],
    "qena":       [
        {"name": "اخبار قنا",           "page_id": "QenaNews"},
    ],
    "luxor":      [
        {"name": "الأقصر اليوم",        "page_id": "LuxorToday"},
    ],
    "aswan":      [
        {"name": "اخبار أسوان",         "page_id": "AswanNews"},
    ],
    "beheira":    [
        {"name": "اخبار البحيرة",       "page_id": "BeheiraNews"},
    ],
    "monufia":    [
        {"name": "اخبار المنوفية",      "page_id": "MonufiaNews"},
    ],
    "giza":       [
        {"name": "أخبار الجيزة",        "page_id": "GizaNewsEG"},
    ],
    "port_said":  [
        {"name": "بورسعيد اليوم",       "page_id": "PortSaidToday"},
    ],
    "suez":       [
        {"name": "اخبار السويس",        "page_id": "SuezNews"},
    ],
    "ismailia":   [
        {"name": "اخبار الإسماعيلية",   "page_id": "IsmailiaNews"},
    ],
    "fayoum":     [
        {"name": "اخبار الفيوم",        "page_id": "FayoumNews"},
    ],
    "beni_suef":  [
        {"name": "اخبار بني سويف",      "page_id": "BeniSuefNews"},
    ],
    "kafr_el_sheikh": [
        {"name": "اخبار كفر الشيخ",     "page_id": "KafrElSheikhNews"},
    ],
    "damietta":   [
        {"name": "اخبار دمياط",         "page_id": "DamiettaNews"},
    ],
}


# ── Apify scraper ────────────────────────────────────────────────────────────

async def _scrape_page_apify(
    page_id: str,
    token: str,
    max_posts: int = 10,
) -> list[dict]:
    """Scrape a Facebook page's recent posts using Apify."""
    import httpx

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.apify.com/v2/acts/apify~facebook-posts-scraper/runs",
            params={"token": token, "waitForFinish": 60},
            json={
                "startUrls": [{"url": f"https://www.facebook.com/{page_id}"}],
                "resultsLimit": max_posts,
            },
        )
        resp.raise_for_status()
        run_data = resp.json().get("data", {})
        dataset_id = run_data.get("defaultDatasetId")
        if not dataset_id:
            return []

        ds_resp = await client.get(
            f"https://api.apify.com/v2/datasets/{dataset_id}/items",
            params={"token": token},
        )
        ds_resp.raise_for_status()
        return ds_resp.json()

    return []


def _parse_apify_post(post: dict, segment: str, page_name: str, governorates: list[str]) -> dict:
    """Convert an Apify Facebook post to our internal format."""
    text = post.get("text", "") or post.get("message", "") or ""
    likes = post.get("likes", 0) or 0
    comments = post.get("comments", 0) or 0
    shares = post.get("shares", 0) or 0

    return {
        "title": text[:120],
        "summary": text[:500],
        "source": f"facebook:{page_name}",
        "tags": [segment],
        "relevance_score": min((likes + comments * 2 + shares * 3) / 10000, 1.0),
        "platform": "facebook",
        "metrics": {
            "post_count": 1,
            "reaction_count": likes,
            "comment_count": comments,
            "share_count": shares,
        },
        "governorates": governorates,
        "reactions_breakdown": post.get("reactionsBreakdown", {}),
    }


# ── Public API ───────────────────────────────────────────────────────────────

async def fetch_facebook_trending(
    country: str = "eg",
    segments: list[str] | None = None,
    include_regional: bool = True,
    max_posts_per_page: int = 5,
) -> list[dict]:
    """
    Fetch trending Facebook posts for Egypt by segment + regional groups.

    Returns list of dicts with: title, summary, tags, relevance_score,
    metrics, governorates, reactions_breakdown.
    """
    if country != "eg":
        logger.warning("Facebook feed only supports Egypt currently")
        return []

    if not _APIFY_TOKEN:
        logger.info("No APIFY_API_TOKEN set — Facebook feed unavailable")
        return []

    segments = segments or list(SEGMENT_PAGES.keys())
    all_posts: list[dict] = []

    # Segment pages (national)
    for segment in segments:
        pages = SEGMENT_PAGES.get(segment, [])
        for page in pages:
            try:
                raw_posts = await _scrape_page_apify(
                    page["page_id"], _APIFY_TOKEN, max_posts=max_posts_per_page
                )
                for post in raw_posts:
                    parsed = _parse_apify_post(post, segment, page["name"], governorates=[])
                    if parsed["relevance_score"] > 0.05:  # filter noise
                        all_posts.append(parsed)
                logger.info("Facebook %s/%s: %d posts", segment, page["name"], len(raw_posts))
            except Exception as exc:
                logger.warning("Facebook scrape failed for %s: %s", page["name"], exc)

    # Regional pages
    if include_regional:
        for gov_code, pages in REGIONAL_PAGES.items():
            for page in pages:
                try:
                    raw_posts = await _scrape_page_apify(
                        page["page_id"], _APIFY_TOKEN, max_posts=max_posts_per_page
                    )
                    for post in raw_posts:
                        parsed = _parse_apify_post(
                            post, "regional", page["name"], governorates=[gov_code]
                        )
                        all_posts.append(parsed)
                    logger.info("Facebook regional %s/%s: %d posts", gov_code, page["name"], len(raw_posts))
                except Exception as exc:
                    logger.debug("Facebook regional scrape failed for %s/%s: %s",
                                 gov_code, page["name"], exc)

    logger.info("Total Facebook posts collected: %d", len(all_posts))

    # Sort by relevance and return top posts
    all_posts.sort(key=lambda p: p["relevance_score"], reverse=True)
    return all_posts


async def fetch_segment_top_posts(
    segment: str,
    max_per_page: int = 10,
) -> list[dict]:
    """Fetch top posts for a single segment (convenience wrapper)."""
    return await fetch_facebook_trending(
        segments=[segment],
        include_regional=False,
        max_posts_per_page=max_per_page,
    )


async def fetch_governorate_posts(
    governorate: str,
    max_per_page: int = 10,
) -> list[dict]:
    """Fetch posts from a specific governorate's local pages."""
    if not _APIFY_TOKEN:
        return []

    pages = REGIONAL_PAGES.get(governorate, [])
    if not pages:
        logger.debug("No regional pages configured for %s", governorate)
        return []

    posts: list[dict] = []
    for page in pages:
        try:
            raw = await _scrape_page_apify(page["page_id"], _APIFY_TOKEN, max_posts=max_per_page)
            for post in raw:
                posts.append(_parse_apify_post(post, "regional", page["name"], [governorate]))
        except Exception as exc:
            logger.debug("Governorate scrape failed for %s/%s: %s", governorate, page["name"], exc)

    return posts
