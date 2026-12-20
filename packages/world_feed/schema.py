# SPDX-License-Identifier: AGPL-3.0-or-later
"""
World Feed schemas — environmental metrics, hot topics, calendar events.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional


# ── Governorate geography (Egypt's 27 governorates) ─────────────────────────

GOVERNORATES: dict[str, dict] = {
    # code → {name_en, name_ar, lat, lon, region}
    "cairo":         {"name_en": "Cairo",          "name_ar": "القاهرة",        "lat": 30.04, "lon": 31.24, "region": "cairo"},
    "giza":          {"name_en": "Giza",           "name_ar": "الجيزة",         "lat": 30.01, "lon": 31.21, "region": "cairo"},
    "qalyubia":      {"name_en": "Qalyubia",       "name_ar": "القليوبية",      "lat": 30.33, "lon": 31.22, "region": "cairo"},
    "alexandria":    {"name_en": "Alexandria",      "name_ar": "الإسكندرية",     "lat": 31.20, "lon": 29.92, "region": "alex"},
    "beheira":       {"name_en": "Beheira",         "name_ar": "البحيرة",        "lat": 30.85, "lon": 30.35, "region": "delta"},
    "dakahlia":      {"name_en": "Dakahlia",        "name_ar": "الدقهلية",       "lat": 31.04, "lon": 31.38, "region": "delta"},
    "sharqia":       {"name_en": "Sharqia",         "name_ar": "الشرقية",        "lat": 30.57, "lon": 31.50, "region": "delta"},
    "gharbia":       {"name_en": "Gharbia",         "name_ar": "الغربية",        "lat": 30.87, "lon": 31.03, "region": "delta"},
    "monufia":       {"name_en": "Monufia",         "name_ar": "المنوفية",       "lat": 30.59, "lon": 30.99, "region": "delta"},
    "kafr_el_sheikh":{"name_en": "Kafr El Sheikh",  "name_ar": "كفر الشيخ",      "lat": 31.11, "lon": 30.94, "region": "delta"},
    "damietta":      {"name_en": "Damietta",        "name_ar": "دمياط",          "lat": 31.42, "lon": 31.81, "region": "delta"},
    "port_said":     {"name_en": "Port Said",       "name_ar": "بورسعيد",        "lat": 31.26, "lon": 32.28, "region": "canal"},
    "suez":          {"name_en": "Suez",            "name_ar": "السويس",         "lat": 29.97, "lon": 32.54, "region": "canal"},
    "ismailia":      {"name_en": "Ismailia",        "name_ar": "الإسماعيلية",    "lat": 30.60, "lon": 32.27, "region": "canal"},
    "fayoum":        {"name_en": "Fayoum",          "name_ar": "الفيوم",         "lat": 29.31, "lon": 30.84, "region": "upper_egypt"},
    "beni_suef":     {"name_en": "Beni Suef",       "name_ar": "بني سويف",       "lat": 29.07, "lon": 31.10, "region": "upper_egypt"},
    "minya":         {"name_en": "Minya",            "name_ar": "المنيا",         "lat": 28.09, "lon": 30.75, "region": "upper_egypt"},
    "asyut":         {"name_en": "Asyut",            "name_ar": "أسيوط",          "lat": 27.18, "lon": 31.17, "region": "upper_egypt"},
    "sohag":         {"name_en": "Sohag",            "name_ar": "سوهاج",          "lat": 26.56, "lon": 31.69, "region": "upper_egypt"},
    "qena":          {"name_en": "Qena",             "name_ar": "قنا",            "lat": 26.16, "lon": 32.73, "region": "upper_egypt"},
    "luxor":         {"name_en": "Luxor",            "name_ar": "الأقصر",         "lat": 25.69, "lon": 32.64, "region": "upper_egypt"},
    "aswan":         {"name_en": "Aswan",            "name_ar": "أسوان",          "lat": 24.09, "lon": 32.90, "region": "upper_egypt"},
    "red_sea":       {"name_en": "Red Sea",          "name_ar": "البحر الأحمر",   "lat": 27.18, "lon": 33.80, "region": "frontier"},
    "new_valley":    {"name_en": "New Valley",       "name_ar": "الوادي الجديد",  "lat": 25.44, "lon": 30.55, "region": "frontier"},
    "matrouh":       {"name_en": "Matrouh",          "name_ar": "مطروح",          "lat": 31.35, "lon": 27.18, "region": "frontier"},
    "north_sinai":   {"name_en": "North Sinai",      "name_ar": "شمال سيناء",     "lat": 30.99, "lon": 33.79, "region": "sinai"},
    "south_sinai":   {"name_en": "South Sinai",      "name_ar": "جنوب سيناء",     "lat": 28.49, "lon": 33.84, "region": "sinai"},
}

# Region groupings for hot topics regional layer
REGIONS: dict[str, list[str]] = {
    "cairo":       ["cairo", "giza", "qalyubia"],
    "alex":        ["alexandria"],
    "delta":       ["beheira", "dakahlia", "sharqia", "gharbia", "monufia", "kafr_el_sheikh", "damietta"],
    "canal":       ["port_said", "suez", "ismailia"],
    "upper_egypt": ["fayoum", "beni_suef", "minya", "asyut", "sohag", "qena", "luxor", "aswan"],
    "frontier":    ["red_sea", "new_valley", "matrouh", "north_sinai", "south_sinai"],
}


# ── Weather ──────────────────────────────────────────────────────────────────

@dataclass
class WeatherSnapshot:
    """Daily weather for one governorate."""
    governorate: str
    date: str                       # YYYY-MM-DD
    temp_max_c: float
    temp_min_c: float
    humidity_pct: float
    precipitation_mm: float
    wind_speed_kmh: float
    weather_code: int               # WMO weather code
    is_dust_storm: bool = False     # khamsin / dust storm flag
    uv_index: float = 0.0

    @property
    def description(self) -> str:
        """Human-readable weather summary in Arabic."""
        if self.is_dust_storm:
            return f"عاصفة ترابية — {self.temp_max_c:.0f}°م"
        if self.precipitation_mm > 5:
            return f"أمطار ({self.precipitation_mm:.0f}مم) — {self.temp_max_c:.0f}°م"
        if self.temp_max_c > 42:
            return f"حر شديد — {self.temp_max_c:.0f}°م"
        if self.temp_max_c < 10:
            return f"بارد — {self.temp_max_c:.0f}°م"
        return f"صحو — {self.temp_max_c:.0f}/{self.temp_min_c:.0f}°م"


# ── Commodity Prices ─────────────────────────────────────────────────────────

@dataclass
class CommodityPrices:
    """Daily commodity prices (EGP)."""
    date: str
    governorate: str = "national"   # "national" for nationwide, else governorate code
    bread_baladi: Optional[float] = None        # per loaf
    rice_kg: Optional[float] = None
    oil_liter: Optional[float] = None           # cooking oil
    chicken_kg: Optional[float] = None
    tomatoes_kg: Optional[float] = None
    onions_kg: Optional[float] = None
    fuel_92_liter: Optional[float] = None       # petrol 92
    fuel_diesel_liter: Optional[float] = None
    usd_egp: Optional[float] = None             # exchange rate
    gold_21k_gram: Optional[float] = None

    @property
    def summary_ar(self) -> str:
        parts = []
        if self.usd_egp:
            parts.append(f"الدولار: {self.usd_egp:.2f} ج.م")
        if self.chicken_kg:
            parts.append(f"الفراخ: {self.chicken_kg:.0f} ج.م/كجم")
        if self.tomatoes_kg:
            parts.append(f"الطماطم: {self.tomatoes_kg:.0f} ج.م/كجم")
        if self.gold_21k_gram:
            parts.append(f"الذهب ٢١: {self.gold_21k_gram:.0f} ج.م/جرام")
        return " | ".join(parts) if parts else "لا توجد بيانات أسعار"


# ── Football Results ─────────────────────────────────────────────────────────

@dataclass
class FootballMatch:
    """A single match result."""
    date: str
    competition: str                # "CSL", "CAF_CL", "CAF_CC", "friendly"
    home_team: str
    away_team: str
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    status: str = "scheduled"       # "scheduled", "live", "finished"

    @property
    def result_ar(self) -> str:
        if self.status == "finished" and self.home_score is not None:
            return f"{self.home_team} {self.home_score} - {self.away_score} {self.away_team}"
        return f"{self.home_team} vs {self.away_team} ({self.status})"


# ── Infrastructure ───────────────────────────────────────────────────────────

@dataclass
class PowerCutSchedule:
    """Planned power cut for an area."""
    date: str
    governorate: str
    area: str                       # neighborhood / district
    start_hour: int                 # 0-23
    end_hour: int
    source: str = "eehc"

    @property
    def duration_hours(self) -> int:
        return self.end_hour - self.start_hour


@dataclass
class TrafficIndex:
    """Traffic congestion index for a governorate."""
    date: str
    governorate: str
    congestion_level: float         # 0.0 (empty) to 1.0 (gridlock)
    peak_hour: int = 8              # typical worst hour (0-23)


# ── Composite daily metrics ──────────────────────────────────────────────────

@dataclass
class DailyMetrics:
    """All environmental metrics for one day, per governorate."""
    date: str
    governorate: str
    weather: Optional[WeatherSnapshot] = None
    prices: Optional[CommodityPrices] = None
    football: list[FootballMatch] = field(default_factory=list)
    power_cuts: list[PowerCutSchedule] = field(default_factory=list)
    traffic: Optional[TrafficIndex] = None

    def mood_modifiers(self) -> dict[str, float]:
        """
        Compute mood modifier deltas from environmental conditions.
        Returns segment-keyed modifiers (e.g. "all", "football_fans:ahly").
        Pure arithmetic — no LLM.
        """
        mods: dict[str, float] = {}

        # Weather effects
        if self.weather:
            if self.weather.is_dust_storm:
                mods["all"] = mods.get("all", 0) - 0.15
            if self.weather.temp_max_c > 42:
                mods["all"] = mods.get("all", 0) - 0.10
                mods["outdoor_workers"] = mods.get("outdoor_workers", 0) - 0.25
            if self.weather.temp_max_c < 10:
                mods["rural"] = mods.get("rural", 0) - 0.10

        # Power cuts
        if self.power_cuts:
            total_hours = sum(pc.duration_hours for pc in self.power_cuts)
            if total_hours > 4:
                mods["all"] = mods.get("all", 0) - 0.20
            elif total_hours > 0:
                mods["all"] = mods.get("all", 0) - 0.08

        # Football results
        for match in self.football:
            if match.status == "finished" and match.home_score is not None:
                diff = (match.home_score or 0) - (match.away_score or 0)
                club_key = match.home_team.lower().replace(" ", "_")
                if diff > 0:
                    mods[f"football_fans:{club_key}"] = 0.25
                elif diff < 0:
                    mods[f"football_fans:{club_key}"] = -0.25
                else:
                    mods[f"football_fans:{club_key}"] = -0.05
                # Away team inverse
                away_key = match.away_team.lower().replace(" ", "_")
                if diff > 0:
                    mods[f"football_fans:{away_key}"] = -0.20
                elif diff < 0:
                    mods[f"football_fans:{away_key}"] = 0.20

        # Traffic
        if self.traffic and self.traffic.congestion_level > 0.7:
            mods["commuters"] = mods.get("commuters", 0) - 0.10

        return mods

    def to_dict(self) -> dict:
        d: dict = {"date": self.date, "governorate": self.governorate}
        if self.weather:
            d["weather"] = {
                "temp_max_c": self.weather.temp_max_c,
                "temp_min_c": self.weather.temp_min_c,
                "humidity_pct": self.weather.humidity_pct,
                "precipitation_mm": self.weather.precipitation_mm,
                "wind_speed_kmh": self.weather.wind_speed_kmh,
                "weather_code": self.weather.weather_code,
                "is_dust_storm": self.weather.is_dust_storm,
                "description": self.weather.description,
            }
        if self.prices:
            d["prices"] = {
                k: v for k, v in {
                    "usd_egp": self.prices.usd_egp,
                    "bread_baladi": self.prices.bread_baladi,
                    "chicken_kg": self.prices.chicken_kg,
                    "tomatoes_kg": self.prices.tomatoes_kg,
                    "onions_kg": self.prices.onions_kg,
                    "rice_kg": self.prices.rice_kg,
                    "oil_liter": self.prices.oil_liter,
                    "fuel_92_liter": self.prices.fuel_92_liter,
                    "gold_21k_gram": self.prices.gold_21k_gram,
                }.items() if v is not None
            }
            d["prices"]["summary"] = self.prices.summary_ar
        if self.football:
            d["football"] = [
                {"home": m.home_team, "away": m.away_team,
                 "score": f"{m.home_score}-{m.away_score}" if m.status == "finished" else None,
                 "competition": m.competition, "status": m.status}
                for m in self.football
            ]
        if self.power_cuts:
            d["power_cuts"] = [
                {"area": pc.area, "hours": f"{pc.start_hour:02d}:00-{pc.end_hour:02d}:00"}
                for pc in self.power_cuts
            ]
        if self.traffic:
            d["traffic"] = {
                "congestion": self.traffic.congestion_level,
                "peak_hour": self.traffic.peak_hour,
            }
        d["mood_modifiers"] = self.mood_modifiers()
        return d
