# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Current entertainment context — manually curated per season.

Updated each Ramadan / major entertainment season with what's actually
trending. Written in colloquial Arabic so it doesn't contaminate the
persona's dialect.

This is injected into persona prompts as ambient cultural awareness —
"what everyone is watching/talking about right now."

Update frequency: manually, each Ramadan + quarterly for movies/music.
"""
from __future__ import annotations

from datetime import date


def get_entertainment_context(target_date: date | None = None) -> str:
    """
    Return current entertainment context in colloquial Arabic.
    Updated manually per season.
    """
    target_date = target_date or date.today()
    year = target_date.year
    month = target_date.month

    # Determine which context to use
    # Ramadan 2026: Feb 18 - Mar 19
    # Ramadan 2027: Feb 7 - Mar 8 (approx)
    is_ramadan_season = (
        (year == 2026 and 2 <= month <= 4) or  # Ramadan + post-Ramadan buzz
        (year == 2027 and 1 <= month <= 4)
    )

    if year >= 2026 and is_ramadan_season:
        return _RAMADAN_2026
    elif year >= 2026:
        return _GENERAL_2026
    else:
        return _GENERAL_2025


# ── Ramadan 2026 ─────────────────────────────────────────────────────────────
# UPDATE THIS BLOCK with actual 2026 Ramadan series when they air

_RAMADAN_2026 = """مسلسلات رمضان 2026 اللي الناس بتتكلم عنها:
- "تحت الوصاية 2" — منى زكي، الجزء التاني واتعمل عليه ضجة كبيرة
- "جعفر العمدة 2" — محمد رمضان رجع تاني، الناس بين مؤيد ومعارض
- "صلة رحم" — ياسمين عبد العزيز بعد غياب، كلام كتير على أدائها
- "المداح 4" — حمادة هلال، الجن والشياطين والناس لسه بتتابع
- "بابا جه" — أكرم حسني، كوميدي والناس بتحبه عشان خفيف
- "العتاولة 2" — أحمد السقا ومحمد هنيدي، أكشن وكوميدي
- "نعمة الأفوكاتو" — محمد ممدوح، دراما قانونية

أغاني وأحداث:
- عمرو دياب نزّل أغنية جديدة وزي العادة الناس اتقسمت
- ويجز عمل حفلة كبيرة قبل رمضان
- مهرجانات لسه مسيطرة في الشارع بس الناس بتقول "خلاص كفاية"

أفلام العيد اللي الناس مستنياها:
- "ولاد رزق 3" — الكل مستني الجزء التالت
- فيلم كريم عبد العزيز الجديد

المشاكل والدراما:
- محمد رمضان دايمًا عليه كلام على السوشيال ميديا
- مقارنات بين مسلسلات السنادي ومسلسلات رمضان اللي فات"""


# ── General 2026 (non-Ramadan) ───────────────────────────────────────────────

_GENERAL_2026 = """اللي الناس بتتفرج عليه وبتتكلم عنه دلوقتي:
- نتفليكس: "أصحاب ولا أعز" لسه بيتكلموا عنه، و"Perfect Strangers" النسخة المصري
- شاهد: مسلسلات جديدة كل شهر
- "ولاد رزق 2" لسه بيتعاد على القنوات والناس بتحفظ الريبليكات
- "الفيل الأزرق 2" — كريم عبد العزيز ونيللي كريم
- "كيرة والجن" — أحمد عز وكريم عبد العزيز، فيلم كبير

موسيقى:
- عمرو دياب لسه رقم واحد عند الكبار
- ويجز ومروان بابلو عند الشباب
- مهرجانات: حسن شاكوش وحمو بيكا بس الناس بقت بتزهق
- كايروكي لسه عندهم جمهور

ريبليكات الناس بتقولها دلوقتي:
- "يا صديقي" (ولاد رزق)
- "أنا مش حرامي أنا بسرق" (اللمبي)
- "اللي اختشوا ماتوا" (الكيت كات)
- "هو أنا ناقص" (محمد هنيدي)"""


# ── General 2025 fallback ────────────────────────────────────────────────────

_GENERAL_2025 = """اللي الناس بتتفرج عليه:
- "ولاد رزق" — الريبليكات بتاعته في كل مكان
- "الفيل الأزرق" — كريم عبد العزيز
- "عسل أسود" — أحمد حلمي
- مسلسلات تركي مدبلجة لسه منتشرة
- عمرو دياب ملك الأغاني عند الكبار، ويجز عند الشباب"""
