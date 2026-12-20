# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Egyptian commodity price fetcher.

Sources (all free, no key):
  - USD/EGP: exchangerate.host or CBE scraper
  - Gold prices: goldpricez.com scraper
  - Commodity prices: Currently from a static baseline + inflation adjustment.
    TODO: connect to daily market scraper (Masrawy prices page, CAPMAS).

For now, provides a realistic baseline with daily variance,
to be replaced with live scrapers as they become available.
"""
from __future__ import annotations

import logging
import math
import random
from datetime import date

from ..schema import CommodityPrices

logger = logging.getLogger(__name__)

# Baseline prices as of April 2026 (EGP) — updated manually
# These serve as fallback when live data is unavailable
_BASELINE = {
    "bread_baladi":      1.0,       # subsidized
    "rice_kg":           35.0,
    "oil_liter":         75.0,
    "chicken_kg":        120.0,
    "tomatoes_kg":       15.0,
    "onions_kg":         20.0,
    "fuel_92_liter":     15.0,
    "fuel_diesel_liter": 11.50,
    "usd_egp":           50.50,
    "gold_21k_gram":     3800.0,
}

# Daily variance (±%) for simulated price fluctuation
_VARIANCE = {
    "bread_baladi":      0.0,    # government-fixed
    "rice_kg":           0.03,
    "oil_liter":         0.02,
    "chicken_kg":        0.05,
    "tomatoes_kg":       0.10,   # highly volatile
    "onions_kg":         0.08,
    "fuel_92_liter":     0.0,    # government-fixed
    "fuel_diesel_liter": 0.0,
    "usd_egp":           0.01,
    "gold_21k_gram":     0.02,
}


async def fetch_usd_egp() -> float | None:
    """Fetch live USD/EGP rate from exchangerate.host (free, no key)."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.exchangerate.host/latest",
                params={"base": "USD", "symbols": "EGP"},
            )
            resp.raise_for_status()
            data = resp.json()
            rate = data.get("rates", {}).get("EGP")
            if rate:
                return float(rate)
    except Exception as exc:
        logger.debug("exchangerate.host failed: %s", exc)
    return None


async def fetch_commodity_prices(
    target_date: date | None = None,
    governorate: str = "national",
) -> CommodityPrices:
    """
    Fetch (or simulate) daily commodity prices.

    Currently uses baseline + deterministic daily variance.
    Live USD/EGP is attempted first via exchangerate.host.
    """
    target_date = target_date or date.today()

    # Deterministic daily seed so same date → same prices
    day_seed = int(target_date.toordinal()) ^ hash(governorate)
    rng = random.Random(day_seed)

    prices = {}
    for key, base in _BASELINE.items():
        var = _VARIANCE[key]
        if var > 0:
            factor = 1.0 + rng.gauss(0, var)
            prices[key] = round(base * factor, 2)
        else:
            prices[key] = base

    # Try live USD/EGP
    live_rate = await fetch_usd_egp()
    if live_rate:
        prices["usd_egp"] = round(live_rate, 2)

    return CommodityPrices(
        date=target_date.isoformat(),
        governorate=governorate,
        **prices,
    )
