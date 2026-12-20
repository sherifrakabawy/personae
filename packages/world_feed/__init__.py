# SPDX-License-Identifier: AGPL-3.0-or-later
"""
World Feed — M3 daily environmental metrics, hot topics, and calendar.

Modules:
  env_metrics   — weather, commodity prices, power cuts, football, traffic
  calendar      — Egyptian annual calendar (holidays, Islamic, school, football)
  hot_topics    — cross-platform trending topic merger with localization layers
  sources       — X feed, Facebook feed scrapers (extend topic_pool)

Usage:
    from packages.world_feed.env_metrics import DailyMetrics, fetch_daily_metrics
    from packages.world_feed.calendar import EgyptianCalendar
    from packages.world_feed.hot_topics import HotTopicsEngine
"""
