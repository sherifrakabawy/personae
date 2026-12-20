# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Open-Meteo weather fetcher — free, no API key, per-governorate.

API docs: https://open-meteo.com/en/docs
Rate limit: ~10,000 requests/day (generous).
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

from ..schema import GOVERNORATES, WeatherSnapshot

logger = logging.getLogger(__name__)

_API_BASE = "https://api.open-meteo.com/v1/forecast"

# WMO weather codes that indicate dust storms
_DUST_CODES = {77, 85, 86}  # not official WMO dust, but Open-Meteo maps dust events here
# More accurately, codes in the sand/dust range:
_SANDSTORM_CODES = set(range(30, 36))  # WMO 30-35 are dust/sand phenomena


async def fetch_weather(
    target_date: date | None = None,
    governorates: list[str] | None = None,
) -> list[WeatherSnapshot]:
    """
    Fetch daily weather for Egyptian governorates from Open-Meteo.

    Args:
        target_date:   Date to fetch (default: today).
        governorates:  List of governorate codes (default: all 27).

    Returns:
        List of WeatherSnapshot, one per governorate.
    """
    try:
        import httpx
    except ImportError:
        raise ImportError("httpx required: pip install httpx")

    target_date = target_date or date.today()
    gov_codes = governorates or list(GOVERNORATES.keys())

    results: list[WeatherSnapshot] = []

    # Batch into groups of 5 to avoid hammering the API
    async with httpx.AsyncClient(timeout=15.0) as client:
        for code in gov_codes:
            gov = GOVERNORATES.get(code)
            if not gov:
                logger.warning("Unknown governorate code: %s", code)
                continue

            params = {
                "latitude": gov["lat"],
                "longitude": gov["lon"],
                "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,"
                         "precipitation_sum,wind_speed_10m_max,weather_code,uv_index_max",
                "timezone": "Africa/Cairo",
                "start_date": target_date.isoformat(),
                "end_date": target_date.isoformat(),
            }

            try:
                resp = await client.get(_API_BASE, params=params)
                resp.raise_for_status()
                data = resp.json()

                daily = data.get("daily", {})
                if not daily.get("temperature_2m_max"):
                    logger.warning("No weather data for %s on %s", code, target_date)
                    continue

                wcode = int(daily["weather_code"][0]) if daily.get("weather_code") else 0
                is_dust = wcode in _DUST_CODES or wcode in _SANDSTORM_CODES

                # Open-Meteo also flags high wind + low humidity in arid areas
                wind = float(daily.get("wind_speed_10m_max", [0])[0])
                humidity = float(daily.get("relative_humidity_2m_mean", [50])[0])
                if wind > 50 and humidity < 20 and not is_dust:
                    is_dust = True  # likely khamsin conditions

                results.append(WeatherSnapshot(
                    governorate=code,
                    date=target_date.isoformat(),
                    temp_max_c=float(daily["temperature_2m_max"][0]),
                    temp_min_c=float(daily["temperature_2m_min"][0]),
                    humidity_pct=humidity,
                    precipitation_mm=float(daily.get("precipitation_sum", [0])[0]),
                    wind_speed_kmh=wind,
                    weather_code=wcode,
                    is_dust_storm=is_dust,
                    uv_index=float(daily.get("uv_index_max", [0])[0]),
                ))

            except Exception as exc:
                logger.warning("Weather fetch failed for %s: %s", code, exc)

    logger.info("Fetched weather for %d/%d governorates on %s",
                len(results), len(gov_codes), target_date)
    return results
