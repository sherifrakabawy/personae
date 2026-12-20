# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Topic pool — supplies trending topics to the feed scheduler.

Sources:
  - RSS feeds (no credentials, configurable per country)
  - GDELT Project API (free, no credentials)
  - Manual injection via API

Usage:
    from packages.topic_pool.pool import TopicPool
    pool = TopicPool(country="eg")
    await pool.refresh()
    topic = pool.sample()
"""
