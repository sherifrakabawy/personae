# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Daily Environmental Metrics — fetches all metrics for all governorates.

Combines: weather (Open-Meteo), commodity prices, football results,
power cut schedules, traffic index into a single DailyMetrics per governorate.

Output: JSON file at output/daily_metrics/YYYY-MM-DD.json
"""
from __future__ import annotations

import json
import logging
import pathlib
from datetime import date

from .schema import GOVERNORATES, DailyMetrics

logger = logging.getLogger(__name__)

_OUTPUT_DIR = pathlib.Path(__file__).parents[2] / "output" / "daily_metrics"


async def fetch_daily_metrics(
    target_date: date | None = None,
    governorates: list[str] | None = None,
    include_football: bool = True,
) -> dict[str, DailyMetrics]:
    """
    Fetch all environmental metrics for all governorates.

    Returns:
        Dict of governorate_code → DailyMetrics.
    """
    from .sources.weather import fetch_weather
    from .sources.commodities import fetch_commodity_prices
    from .sources.football import fetch_football

    target_date = target_date or date.today()
    gov_codes = governorates or list(GOVERNORATES.keys())

    # Fetch weather for all governorates (batched)
    weather_list = await fetch_weather(target_date, gov_codes)
    weather_by_gov = {w.governorate: w for w in weather_list}

    # Fetch national commodity prices (one call)
    prices = await fetch_commodity_prices(target_date)

    # Fetch football matches (shared across all governorates)
    football_matches = []
    if include_football:
        football_matches = await fetch_football(target_date)

    # Build per-governorate metrics
    results: dict[str, DailyMetrics] = {}
    for code in gov_codes:
        results[code] = DailyMetrics(
            date=target_date.isoformat(),
            governorate=code,
            weather=weather_by_gov.get(code),
            prices=prices,
            football=football_matches,
            # power_cuts and traffic are empty until scrapers are built
        )

    logger.info("Built daily metrics for %d governorates on %s", len(results), target_date)
    return results


async def fetch_and_save(
    target_date: date | None = None,
    governorates: list[str] | None = None,
) -> pathlib.Path:
    """Fetch metrics and write to output/daily_metrics/YYYY-MM-DD.json."""
    target_date = target_date or date.today()
    metrics = await fetch_daily_metrics(target_date, governorates)

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUTPUT_DIR / f"{target_date.isoformat()}.json"

    data = {code: m.to_dict() for code, m in metrics.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info("Saved daily metrics to %s", out_path)
    return out_path
