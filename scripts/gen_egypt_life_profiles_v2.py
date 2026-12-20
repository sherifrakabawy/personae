#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Generate and cache SegmentLifeProfile for all 48 Egypt segments (v2).

Segment key format: {residence}_{age_band}_{wealth_tier}_{gender}
  residence:   urban | rural
  age_band:    18_34 | 35_54 | 55plus
  wealth_tier: low | lower_middle | upper_middle | high
  gender:      male | female

Existing 6 legacy profiles (no wealth/gender suffix) are migrated to
eg_{residence}_{age_band}_lower_middle_{gender}.json — generating both
male and female variants from the existing gender-neutral text as a
starting point, then generating all remaining 36 net-new profiles.

Usage:
    cd personae/apps/api
    ANTHROPIC_API_KEY=sk-ant-... conda run -n base python ../../scripts/gen_egypt_life_profiles_v2.py
"""
import asyncio
import json
import os
import pathlib
import sys

_SCRIPT_DIR = pathlib.Path(__file__).parent
sys.path.insert(0, str(_SCRIPT_DIR / ".." / "apps" / "api"))
sys.path.insert(0, str(_SCRIPT_DIR / ".."))

import litellm
litellm.drop_params = True

from packages.life_sim.generator import generate_and_cache_profile, PROFILES_DIR

EG_STRUCTURAL = {
    "inflation": 24.1,
    "unemployment": 6.9,
    "gini": 0.315,
    "gdp_growth": 3.8,
    "consumer_confidence": 38.4,
}

LLM_CONFIG = {
    "model": "claude-haiku-4-5-20251001",
    "temperature": 0.4,
    "max_tokens": 1500,
}

# ---------------------------------------------------------------------------
# Segment descriptions — 48 total (2 genders × 2 residences × 3 ages × 4 wealth)
# ---------------------------------------------------------------------------
# Each description is the `segment_description` passed to the life-sim pipeline.
# They are intentionally specific: occupation, income range, neighbourhood type,
# housing, key financial behaviour, and one salient life tension.

_DESCS: dict[tuple, str] = {

    # ═══════════════════════════════════════════════════════════════════════
    # RURAL — MALE
    # ═══════════════════════════════════════════════════════════════════════

    ("rural", "18_34", "low", "male"): (
        "Young rural Egyptian man, 18–34, low wealth. Landless agricultural day "
        "labourer in Upper Egypt (Sohag or Assiut), earning ₤2,000–2,800/mo ($55–75) "
        "through irregular wage work during harvest seasons and construction off-season. "
        "No bank account; borrows from a village lender at punishing rates. "
        "Dropped out after preparatory school; married young with two children. "
        "Lives in a one-room mud-brick house on rented land; food insecurity is real "
        "in the agricultural off-season. Aspires to migrate to Cairo but lacks the savings."
    ),
    ("rural", "18_34", "lower_middle", "male"): (
        "Young rural Egyptian man, 18–34, lower-middle wealth. Smallholder farmer "
        "and seasonal construction worker in Minya or Beni Suef, earning ~₤6,000–7,500/mo "
        "($160–200). Owns or sharecrop-farms a small plot; participates in a gam'iya "
        "savings circle. Has a dormant Banque Misr account opened for subsidy payments. "
        "Secondary education, basic Android smartphone; rents a modest two-room flat. "
        "Newly married, wife is a homemaker; saving slowly to buy a plot of land."
    ),
    ("rural", "18_34", "upper_middle", "male"): (
        "Young rural Egyptian man, 18–34, upper-middle wealth. Primary school teacher "
        "or junior government engineer posted to a Delta governorate town (Gharbia, "
        "Dakahlia), earning ₤10,000–14,000/mo ($270–380) including allowances. "
        "Active Banque Misr account, uses mobile banking, saving in a 3-year "
        "government certificate. Tertiary education; drives a secondhand Hyundai. "
        "Married with one child; plans to buy a subsidised Housing Ministry flat."
    ),
    ("rural", "18_34", "high", "male"): (
        "Young rural Egyptian man, 18–34, high wealth. Son of a prosperous Delta "
        "landowning family in Kafr el-Sheikh or Beheira; manages 20–40 feddan of "
        "rice and wheat. Effective income >$800/mo from crops, rent, and a small "
        "poultry operation. Multiple bank accounts; invests in agricultural inputs "
        "business and USD certificates. University-educated (often a Cairo faculty); "
        "drives a pick-up truck; employs 4–8 seasonal workers. Recently married; "
        "building a new house on family land."
    ),

    ("rural", "35_54", "low", "male"): (
        "Middle-aged rural Egyptian man, 35–54, low wealth. Subsistence farmer on "
        "rented plots in Upper Egypt (Qena or Assiut), income ~₤3,500–5,000/mo "
        "($95–135) — highly seasonal, deficit in off-season months. Chronic informal "
        "debt (fertiliser, school fees). No bank account; government food-subsidy "
        "card is the only formal document. Primary education; large family (5+ children). "
        "Health deteriorating from physical labour; eldest son is starting to work."
    ),
    ("rural", "35_54", "lower_middle", "male"): (
        "Middle-aged rural Egyptian man, 35–54, lower-middle wealth. Smallholder "
        "farmer and part-time microbus driver in Minya Governorate. Income ~₤6,500–8,000/mo "
        "($175–215). Rarely uses his bank account (opened for a government programme). "
        "Secondary education; owns a basic phone; married with three school-age children. "
        "Rents a two-storey brick house; sends remittances to elderly parents. "
        "Dream: own a second feddan of land."
    ),
    ("rural", "35_54", "upper_middle", "male"): (
        "Middle-aged rural Egyptian man, 35–54, upper-middle wealth. Village secondary "
        "school headmaster or agricultural cooperative officer in the Delta, earning "
        "₤13,000–18,000/mo ($350–490). Regular bank user; holds savings in a government "
        "certificate. Tertiary education; owns a modest car and a two-flat building. "
        "Children in private lessons; plans to buy a Cairo flat for his eldest. "
        "Active in local mosque committee and cooperative board."
    ),
    ("rural", "35_54", "high", "male"): (
        "Prosperous middle-aged rural Egyptian man, 35–54, high wealth. Large-scale "
        "Delta farmer or agri-business owner (Beheira or Kafr el-Sheikh) with 50–100 "
        "feddan under cultivation; supplementary income from poultry sheds, fish ponds, "
        "or a building-materials shop. Effective income >$1,100/mo. Multiple CIB or "
        "NBE accounts; invests in USD time deposits and agricultural equipment. "
        "University-educated; owns two cars and a Cairo flat for his university-age "
        "children. Employs 10–25 seasonal workers."
    ),

    ("rural", "55plus", "low", "male"): (
        "Elderly rural Egyptian man, 55+, low wealth. Aging subsistence farmer or "
        "retired day labourer in Upper Egypt, income $80–120/mo (small pension or "
        "remittances from adult children). No bank account; chronic health issues "
        "(hypertension, joint pain); relies heavily on family support. Illiterate "
        "or primary education; lives with adult children. The local government health "
        "clinic is the only healthcare he can afford."
    ),
    ("rural", "55plus", "lower_middle", "male"): (
        "Elderly rural Egyptian man, 55+, lower-middle wealth. Aging smallholder "
        "farmer in Fayoum or Minya; income ~$150–200/mo from seasonal crops plus "
        "a small pension. Has a bank account used only to receive pension payments. "
        "Secondary education; walks to his fields; deep community ties. "
        "Two adult children supporting him; worries about irrigation water access "
        "and rising fertiliser costs."
    ),
    ("rural", "55plus", "upper_middle", "male"): (
        "Elderly rural Egyptian man, 55+, upper-middle wealth. Retired civil servant "
        "or senior agricultural cooperative official in the Delta. Pension "
        "~$420–580/mo plus income from rented land he owns. Regular bank user; "
        "holds government certificates. Tertiary education; owns a car and a "
        "two-storey house. Private health insurance; respected community elder."
    ),
    ("rural", "55plus", "high", "male"): (
        "Wealthy elderly rural Egyptian man, 55+, high wealth. Patriarch of a "
        "large landowning family in the Delta (Beheira or Gharbia). Income "
        ">$1,200/mo from extensive land holdings, rental properties, and a family "
        "agri-business. Multiple bank accounts including a wealth-management product "
        "at a private bank. University-educated; owns multiple properties; widely "
        "respected; active in local Islamic charitable giving (waqf). "
        "Private doctors; travels to Alexandria or Cairo for specialist care."
    ),

    # ═══════════════════════════════════════════════════════════════════════
    # RURAL — FEMALE
    # ═══════════════════════════════════════════════════════════════════════

    ("rural", "18_34", "low", "female"): (
        "Young rural Egyptian woman, 18–34, low wealth. Married homemaker in a "
        "poor Upper Egypt village (Sohag or Assiut). Husband is a day labourer; "
        "household income ~$55–75/mo. She manages the household budget, buys "
        "subsidised bread, and tends a small garden plot for vegetables. "
        "No independent income, no bank account, no phone of her own. "
        "Primary education or less; married at 17–19; two to three children. "
        "Participates in a women's gam'iya circle — her only form of saving. "
        "Financial decisions require her husband's approval."
    ),
    ("rural", "18_34", "lower_middle", "female"): (
        "Young rural Egyptian woman, 18–34, lower-middle wealth. Married homemaker "
        "in a Delta or Minya village; husband is a smallholder farmer. Household "
        "income ~$175–210/mo. She manages household spending, raises poultry in "
        "the courtyard, and participates in a gam'iya. No formal bank account in "
        "her own name. Secondary education; owns a basic smartphone shared with "
        "her husband; two children, youngest still nursing. Aspires to have a "
        "small income-generating project (sewing, food sales)."
    ),
    ("rural", "18_34", "upper_middle", "female"): (
        "Young rural Egyptian woman, 18–34, upper-middle wealth. Primary schoolteacher "
        "in a Delta governorate (Gharbia or Dakahlia). Her own salary ~$260–360/mo; "
        "husband also works. Has her own Banque Misr account; uses mobile banking. "
        "Tertiary education (education faculty); owns a smartphone. Married with "
        "one child; lives in a decent flat; sends money to her parents. "
        "Financially independent in ways unusual for her peer group."
    ),
    ("rural", "18_34", "high", "female"): (
        "Young rural Egyptian woman, 18–34, high wealth. Daughter of a prosperous "
        "Delta landowning family; married to a similarly affluent family. "
        "Household income >$800/mo. Manages household finances jointly with her "
        "husband; has her own CIB or NBE account. University-educated; "
        "drives her own car; children in private schools. Buys gold jewellery as "
        "savings; holidays in Alexandria or North Coast annually."
    ),

    ("rural", "35_54", "low", "female"): (
        "Middle-aged rural Egyptian woman, 35–54, low wealth. Homemaker and "
        "subsistence farmer's wife in Upper Egypt. Household income ~$95–135/mo; "
        "she supplements by selling eggs or handmade goods at the local market. "
        "No bank account; manages household debt informally. Primary education "
        "or less; five or more children; eldest children starting to work. "
        "Chronic stress from food costs and husband's health; her own health "
        "largely neglected."
    ),
    ("rural", "35_54", "lower_middle", "female"): (
        "Middle-aged rural Egyptian woman, 35–54, lower-middle wealth. Homemaker "
        "in Minya or Fayoum; husband is a farmer and part-time driver. Household "
        "income ~$175–215/mo. She runs a weekly women's gam'iya and manages "
        "the household budget. Secondary education; owns a basic phone; "
        "three school-age children. Participates in a government social-protection "
        "programme (Takaful/Karama) — the card is in her name, making her the "
        "de facto financial manager."
    ),
    ("rural", "35_54", "upper_middle", "female"): (
        "Middle-aged rural Egyptian woman, 35–54, upper-middle wealth. "
        "Secondary-school Arabic teacher or government nurse in a Delta town. "
        "Her own salary ~$350–480/mo; household dual income with husband. "
        "Active bank account; saving in certificates for children's university. "
        "Tertiary education; owns a smartphone; children in private lessons. "
        "Manages the household finances; more financially independent than most "
        "peers; participates in a professional women's social group."
    ),
    ("rural", "35_54", "high", "female"): (
        "Prosperous middle-aged rural Egyptian woman, 35–54, high wealth. "
        "Wife and co-manager of a large Delta farming operation or agri-business; "
        "also may run a private pharmacy or clinic in the nearest town. "
        "Effective household income >$1,100/mo. Has her own CIB account; "
        "manages family savings and investments. University-educated; owns a car; "
        "children in private Cairo schools. Widely respected; philanthropic "
        "in the local community."
    ),

    ("rural", "55plus", "low", "female"): (
        "Elderly rural Egyptian woman, 55+, low wealth. Widow or wife of a "
        "disabled farmer in Upper Egypt. Income ~$70–110/mo from small pension "
        "or remittances. No bank account; health issues (diabetes, arthritis) "
        "treated at government clinic only. Illiterate or primary education; "
        "lives with adult son's family; manages household for grandchildren. "
        "Deep reliance on social solidarity — mosque charity and family."
    ),
    ("rural", "55plus", "lower_middle", "female"): (
        "Elderly rural Egyptian woman, 55+, lower-middle wealth. Farmer's wife "
        "or widow in Fayoum or Minya. Household income ~$150–200/mo including "
        "husband's pension. Government Takaful/Karama card in her name; rarely "
        "uses the linked bank account. Secondary education; active in local "
        "women's social network; grandchildren living in the household. "
        "Manages family food budget with great frugality."
    ),
    ("rural", "55plus", "upper_middle", "female"): (
        "Elderly rural Egyptian woman, 55+, upper-middle wealth. Retired "
        "schoolteacher or government health nurse in the Delta. Pension "
        "~$400–560/mo; owns a small flat and some gold jewellery. "
        "Regular bank user; some savings. Tertiary education; private doctor "
        "for her diabetes management; active in the local mosque women's group. "
        "Financially comfortable; helps adult children with occasional transfers."
    ),
    ("rural", "55plus", "high", "female"): (
        "Wealthy elderly rural Egyptian woman, 55+, high wealth. Matriarch of "
        "a large Delta landowning family; substantial gold jewellery holdings "
        "and property income >$1,000/mo. Has her own NBE account; respected "
        "family decision-maker. University-educated or from an educated family; "
        "private specialist healthcare; travels to Cairo or Alexandria for "
        "medical appointments; generous donor to local mosque and school."
    ),

    # ═══════════════════════════════════════════════════════════════════════
    # URBAN — MALE
    # ═══════════════════════════════════════════════════════════════════════

    ("urban", "18_34", "low", "male"): (
        "Young urban Egyptian man, 18–34, low wealth. Informal-sector worker in "
        "a Cairo ashwa'iyyat (Imbaba, Ain Shams, or Manshiyet Nasser) — street "
        "vendor, tea carrier, or construction day labourer. Income ~$100–140/mo; "
        "no bank account; borrows from a moneylender at 5–10% per month. "
        "Dropped out of secondary school; rents a room with two other men. "
        "Single or newly married; sends money back to family in Upper Egypt. "
        "Dreams of saving enough to open a small kiosk."
    ),
    ("urban", "18_34", "lower_middle", "male"): (
        "Young urban Egyptian man, 18–34, lower-middle wealth. Retail shop "
        "assistant, call-centre agent, or junior government clerk in a Cairo "
        "suburb (Shubra, Helwan, or Nasr City outskirts). Income ~$180–250/mo; "
        "salary deposited in a Banque Misr account he rarely monitors. "
        "Owns a midrange Android smartphone; uses WhatsApp and TikTok. "
        "Secondary education; rents a room or small flat with flatmates. "
        "Single; saving slowly toward marriage costs (shabka gold, furniture)."
    ),
    ("urban", "18_34", "upper_middle", "male"): (
        "Young urban Egyptian man, 18–34, upper-middle wealth. Junior software "
        "developer or accountant at a formal Cairo company in Maadi or New Cairo. "
        "Income ~$420–660/mo; active CIB or NBE account, credit card, occasional "
        "mobile-banking investments. University-educated; English-proficient; "
        "rents a decent one-bedroom flat. Single or recently married; "
        "saves in government certificates; considering private health insurance."
    ),
    ("urban", "18_34", "high", "male"): (
        "Young affluent urban Egyptian man, 18–34, high wealth. Works in finance, "
        "tech, or a multinational in New Cairo or Zamalek; family background is "
        "upper-middle class. Income >$1,200/mo, plus family allowance. "
        "Premium CIB or HSBC account; USD deposits; credit card used for "
        "travel and online shopping. Drives a private car; shops at City Stars "
        "or Mall of Egypt; international holidays annually. "
        "Bilingual (Arabic/English); postgraduate degree or studying abroad."
    ),

    ("urban", "35_54", "low", "male"): (
        "Middle-aged urban Egyptian man, 35–54, low wealth. Long-term informal "
        "worker in Cairo — microbus driver, building doorman (bawwab), or "
        "market porter. Income ~$130–180/mo; no formal account; chronic debt; "
        "large family in an ashwa'iyyat apartment. Primary education; "
        "health declining from years of physical labour; one child working, "
        "three still in school. Relies on neighbourhood solidarity networks."
    ),
    ("urban", "35_54", "lower_middle", "male"): (
        "Middle-aged urban Egyptian man, 35–54, lower-middle wealth. Mid-level "
        "government employee or owner of a small neighbourhood shop in a Cairo "
        "suburb (Shubra, Helwan, or 10th of Ramadan City). Income ~$260–380/mo; "
        "salary bank account used occasionally; participates in an office gam'iya. "
        "Secondary education; rents a modest two-bedroom flat; children in "
        "public school with private tutoring. Inflation is an acute daily stress."
    ),
    ("urban", "35_54", "upper_middle", "male"): (
        "Middle-aged urban Egyptian man, 35–54, upper-middle wealth. Senior "
        "engineer, private-sector department manager, or doctor with a part-time "
        "clinic in Greater Cairo. Income ~$730–1,100/mo; active bank user; "
        "saving for a second flat or children's education abroad. "
        "Owns a car; children in private schools; private health insurance; "
        "invests in government certificates or a small stock portfolio."
    ),
    ("urban", "35_54", "high", "male"): (
        "Affluent middle-aged urban Egyptian man, 35–54, high wealth. "
        "Successful business owner, senior corporate executive, or established "
        "lawyer or surgeon in New Cairo, Zamalek, or Sheikh Zayed. "
        "Income >$2,200/mo plus business profits or passive income from assets. "
        "Private banking at CIB or a foreign bank; USD and EUR deposits; "
        "owns flat(s) and a car; children in international schools; "
        "regular travel abroad for business and holidays."
    ),

    ("urban", "55plus", "low", "male"): (
        "Elderly urban Egyptian man, 55+, low wealth. Retired informal worker "
        "or long-term unemployed in a Cairo ashwa'iyyat. Income ~$90–130/mo "
        "(small government pension or remittances from adult children). "
        "No active bank account; health issues managed at a government clinic. "
        "Primary education; relies on adult children; declining mobility. "
        "Spends days at the local café; deep neighbourhood social ties."
    ),
    ("urban", "55plus", "lower_middle", "male"): (
        "Elderly urban Egyptian man, 55+, lower-middle wealth. Retired civil "
        "servant in Shubra or Helwan on a government pension ~$250–330/mo. "
        "Bank account used only for pension receipt. Secondary or primary "
        "education; chronic conditions (hypertension, diabetes) managed with "
        "subsidised medications. Fixed income squeezed by 24% inflation; "
        "adult children supplement his income."
    ),
    ("urban", "55plus", "upper_middle", "male"): (
        "Elderly urban Egyptian man, 55+, upper-middle wealth. Retired senior "
        "civil servant or engineer in Nasr City or Mohandessin. "
        "Pension ~$520–760/mo plus rental income from a flat he owns. "
        "Regular bank user; savings in government certificates; private health "
        "insurance. Tertiary education; comfortable retirement but worried about "
        "inflation eroding his purchasing power."
    ),
    ("urban", "55plus", "high", "male"): (
        "Wealthy elderly urban Egyptian man, 55+, high wealth. Retired "
        "businessperson, senior judge, or university professor in Zamalek, "
        "Maadi, or New Cairo. Income >$1,600/mo from pension, dividends, and "
        "property. Premium private banking; USD deposits; owns multiple "
        "properties; travels abroad for specialist healthcare. "
        "Widely respected; active in charitable and professional associations."
    ),

    # ═══════════════════════════════════════════════════════════════════════
    # URBAN — FEMALE
    # ═══════════════════════════════════════════════════════════════════════

    ("urban", "18_34", "low", "female"): (
        "Young urban Egyptian woman, 18–34, low wealth. Married homemaker or "
        "domestic worker in a Cairo ashwa'iyyat (Imbaba or Matariya). "
        "Household income ~$100–140/mo; no independent income or bank account. "
        "Manages the household budget under acute scarcity; buys subsidised "
        "bread daily. Primary education; three small children; husband works "
        "in informal construction. Joins a small women's gam'iya — her only "
        "financial tool. Rarely leaves the neighbourhood alone."
    ),
    ("urban", "18_34", "lower_middle", "female"): (
        "Young urban Egyptian woman, 18–34, lower-middle wealth. "
        "Customer-service agent or junior administrative assistant in a Cairo "
        "government office or private company (Shubra, Helwan). "
        "Income ~$175–250/mo; salary deposited in a bank account. "
        "Secondary education; owns a smartphone; uses WhatsApp heavily. "
        "Single or recently married; contributes to family household income; "
        "saves toward the marriage flat. Wears hijab; manages family social "
        "obligations carefully."
    ),
    ("urban", "18_34", "upper_middle", "female"): (
        "Young urban Egyptian woman, 18–34, upper-middle wealth. Marketing "
        "specialist, junior doctor, or architect at a formal Cairo company "
        "in Maadi or New Cairo. Income ~$400–640/mo; active CIB account; "
        "credit card; uses Instapay and mobile banking. University-educated; "
        "English-proficient; rents a flat with a female flatmate or lives "
        "with parents. Financially independent; saves in government certificates; "
        "plans to travel or pursue a postgraduate degree."
    ),
    ("urban", "18_34", "high", "female"): (
        "Young affluent urban Egyptian woman, 18–34, high wealth. Works in "
        "finance, international NGO, or a multinational in Zamalek or New Cairo; "
        "family background is upper-class. Income >$1,100/mo plus family "
        "support. Premium bank account with wealth-management features; "
        "USD deposits; shops at City Stars and international brands online. "
        "International school background; bilingual; drives her own car; "
        "travels abroad annually; private health insurance."
    ),

    ("urban", "35_54", "low", "female"): (
        "Middle-aged urban Egyptian woman, 35–54, low wealth. Homemaker and "
        "part-time domestic worker in a Cairo ashwa'iyyat. Household income "
        "~$130–180/mo; husband is an informal worker. She manages the household "
        "debt and micro-credit repayments. Primary education; four children; "
        "eldest daughter starting to work. Health issues (anaemia, back pain) "
        "from years of physical household labour; only visits a doctor when "
        "symptoms are severe."
    ),
    ("urban", "35_54", "lower_middle", "female"): (
        "Middle-aged urban Egyptian woman, 35–54, lower-middle wealth. "
        "Homemaker or part-time private-lesson teacher in a Cairo suburb. "
        "Household income ~$260–370/mo (husband's salary plus her tutoring). "
        "Manages family finances; has a bank account via the Takaful/Karama "
        "social programme or husband's salary transfer. Secondary education; "
        "smartphone owner; active on Facebook. Two children in public school "
        "with heavy private-tuition costs."
    ),
    ("urban", "35_54", "upper_middle", "female"): (
        "Middle-aged urban Egyptian woman, 35–54, upper-middle wealth. "
        "Senior nurse, pharmacist, or department head at a private company "
        "in Greater Cairo. Income ~$700–1,050/mo; active bank user; saving "
        "for children's education or a second flat. University-educated; "
        "private health insurance; children in private school. "
        "Financially independent and the primary household financial planner; "
        "invests in gold and government certificates."
    ),
    ("urban", "35_54", "high", "female"): (
        "Affluent middle-aged urban Egyptian woman, 35–54, high wealth. "
        "Successful entrepreneur, senior executive, or specialist doctor in "
        "New Cairo, Zamalek, or Sheikh Zayed. Income >$2,000/mo plus investments "
        "and property. Private banking; USD and EUR deposits; owns flat(s); "
        "children in international school; travels abroad seasonally. "
        "Bilingual; active in philanthropic causes; mentors younger women "
        "professionals."
    ),

    ("urban", "55plus", "low", "female"): (
        "Elderly urban Egyptian woman, 55+, low wealth. Widow or wife of a "
        "disabled informal worker in a Cairo ashwa'iyyat. Income ~$80–120/mo "
        "from a small pension or remittances. No active bank account; "
        "government food-subsidy card is her main formal document. "
        "Primary education or less; manages household for grandchildren; "
        "relies on neighbourhood mosque charity and family for support."
    ),
    ("urban", "55plus", "lower_middle", "female"): (
        "Elderly urban Egyptian woman, 55+, lower-middle wealth. "
        "Homemaker, wife of a retired civil servant in Shubra or Ain Shams. "
        "Household income ~$250–330/mo (husband's pension). Bank account "
        "in her name for government social transfers; rarely used independently. "
        "Secondary education; manages household budget meticulously; "
        "deeply affected by food price inflation. Active in the local mosque "
        "women's group; regular family gatherings."
    ),
    ("urban", "55plus", "upper_middle", "female"): (
        "Elderly urban Egyptian woman, 55+, upper-middle wealth. Retired "
        "professor, senior doctor, or government director in Nasr City or "
        "Mohandessin. Pension ~$500–730/mo plus rental income from a flat. "
        "Regular bank user; private health insurance; some savings in "
        "certificates. Tertiary education; financially independent; "
        "supports adult children occasionally. Active socially and "
        "professionally even in retirement."
    ),
    ("urban", "55plus", "high", "female"): (
        "Wealthy elderly urban Egyptian woman, 55+, high wealth. "
        "Retired businesswoman, judge's wife, or senior academic in Zamalek, "
        "Maadi, or New Cairo. Income >$1,500/mo from pension, property, and "
        "investments. Premium private banking; USD deposits; owns multiple "
        "properties; travels abroad for specialist healthcare and leisure. "
        "Highly educated; active in charitable foundations; matriarchal "
        "figure in an extended upper-class family network."
    ),
}

assert len(_DESCS) == 48, f"Expected 48 descriptions, got {len(_DESCS)}"

# ---------------------------------------------------------------------------
# Migration: rename legacy 6 profiles → _lower_middle_{gender}
# We generate both genders from scratch; legacy files become redundant but
# are kept under their old names for backward compatibility.
# ---------------------------------------------------------------------------

ALL_SEGMENTS = [
    (res, age, wealth, gender)
    for res    in ("rural", "urban")
    for age    in ("18_34", "35_54", "55plus")
    for wealth in ("low", "lower_middle", "upper_middle", "high")
    for gender in ("male", "female")
]
assert len(ALL_SEGMENTS) == 48


async def main():
    print(f"Generating Egypt life profiles — {len(ALL_SEGMENTS)} segments")
    print(f"Model: {LLM_CONFIG['model']}\n")

    sem = asyncio.Semaphore(2)  # two concurrent profiles — each has 8–9 internal LLM calls

    async def gen_one(res, age, wealth, gender):
        segment_key = f"{res}_{age}_{wealth}_{gender}"
        cache_path = PROFILES_DIR / f"eg_{segment_key}.json"
        force = False

        if cache_path.exists():
            try:
                existing = json.loads(cache_path.read_text())
                if not existing.get("survey_relevant_facts"):
                    force = True
                    print(f"  → re-generating {segment_key} (empty)…")
                else:
                    n = len(existing["survey_relevant_facts"])
                    arch = existing.get("persona_archetype", "?")
                    print(f"  ✓ {segment_key}: '{arch}' ({n} facts) — skip")
                    return segment_key, existing
            except Exception:
                force = True
        else:
            print(f"  → generating {segment_key}…")

        desc = _DESCS[(res, age, wealth, gender)]

        async with sem:
            profile = await generate_and_cache_profile(
                country_iso="EG",
                country_name="Egypt",
                segment_key=segment_key,
                segment_description=desc,
                structural_context=EG_STRUCTURAL,
                llm_config=LLM_CONFIG,
                force_regenerate=force,
            )

        arch  = profile.get("persona_archetype", "?")
        inc   = profile.get("occupation", {}).get("monthly_net_income_usd", 0)
        facts = profile.get("survey_relevant_facts", [])
        print(f"  ✓ {segment_key}: '{arch}' ${inc:.0f}/mo {len(facts)} facts")
        return segment_key, profile

    results = await asyncio.gather(*[gen_one(*s) for s in ALL_SEGMENTS])

    ok    = sum(1 for _, p in results if p.get("survey_relevant_facts"))
    empty = len(results) - ok
    print(f"\nDone — {ok} profiles complete, {empty} empty/failed.")
    print(f"Profiles at: {PROFILES_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
