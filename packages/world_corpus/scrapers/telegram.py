# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Telegram backfill — Egyptian public channels full history.

Uses telethon (free, no rate limits on reading public channels).
Requires a Telegram API id/hash from https://my.telegram.org

Channels tracked:
  - News: مصر الآن, الموجز, youm7, masrawy
  - Politics: various public commentary channels
  - Sports: Ahly, Zamalek fan channels
  - Entertainment: Egyptian cinema/series channels

Usage:
    TELEGRAM_API_ID=... TELEGRAM_API_HASH=... python -m packages.world_corpus.scrapers.telegram --year 2023
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from ..schema import SocialPost, raw_path

logger = logging.getLogger(__name__)

_API_ID = os.environ.get("TELEGRAM_API_ID", "")
_API_HASH = os.environ.get("TELEGRAM_API_HASH", "")

# Egyptian public channels to track
CHANNELS = [
    # News
    "masabortel3elay",         # مصراوي
    "youm7news",               # اليوم السابع
    "alabortel3elamedia",      # المصري اليوم
    "babortel3elas",           # بي بي سي عربي
    "skabortel3elay",          # سكاي نيوز عربية

    # Sports
    "AlAhlySCNews",            # الأهلي
    "ZamalekSCnews",           # الزمالك
    "filgoal",                 # في الجول

    # Entertainment
    "elcinema",                # السينما
    "EgyptMovies",             # أفلام مصرية

    # Politics/Commentary
    "egyptforward",            # مصر للأمام
    "akhbabortel3ela",         # أخبار مصر

    # General Egyptian
    "egyptchannel",
    "cairo_news",
]


async def backfill_channel(
    client,
    channel: str,
    start_date: date,
    end_date: date,
    output_dir: pathlib.Path,
) -> dict:
    """Pull all messages from a channel in a date range."""
    from telethon.tl.types import Message

    out_file = output_dir / f"{channel}.jsonl"

    stats = {"messages": 0, "arabic": 0, "colloquial": 0}
    posts: list[dict] = []

    amma_markers = ["بيقول", "عشان", "دلوقتي", "كده", "بتاع", "يعني", "والله",
                    "بجد", "خلاص", "ربنا", "والنبي", "يا سيدي", "بص"]

    try:
        entity = await client.get_entity(channel)

        start_dt = datetime.combine(start_date, datetime.min.time()).replace(tzinfo=timezone.utc)
        end_dt = datetime.combine(end_date, datetime.max.time()).replace(tzinfo=timezone.utc)

        async for message in client.iter_messages(
            entity,
            offset_date=end_dt,
            reverse=False,
            limit=None,
        ):
            if not isinstance(message, Message):
                continue
            if message.date < start_dt:
                break

            text = message.text or ""
            if len(text) < 10:
                continue

            is_arabic = any("\u0600" <= c <= "\u06FF" for c in text)
            if not is_arabic:
                continue

            is_colloquial = any(m in text for m in amma_markers)

            posts.append({
                "date": message.date.strftime("%Y-%m-%d"),
                "text": text[:2000],
                "platform": "telegram",
                "source_id": f"{channel}/{message.id}",
                "source_url": f"https://t.me/{channel}/{message.id}",
                "author": channel,
                "engagement": message.views or 0,
                "language": "ar",
                "is_colloquial": is_colloquial,
            })

            stats["messages"] += 1
            if is_arabic:
                stats["arabic"] += 1
            if is_colloquial:
                stats["colloquial"] += 1

        # Write
        with open(out_file, "w", encoding="utf-8") as f:
            for p in posts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        logger.info("Telegram %s: %d messages (%d colloquial)", channel, stats["messages"], stats["colloquial"])

    except Exception as exc:
        logger.warning("Telegram channel %s failed: %s", channel, exc)
        stats["error"] = str(exc)

    return stats


async def backfill_year(year: int, channels: list[str] | None = None):
    """Backfill all channels for a year."""
    try:
        from telethon import TelegramClient
    except ImportError:
        raise ImportError("telethon required: pip install telethon")

    if not _API_ID or not _API_HASH:
        logger.error("TELEGRAM_API_ID and TELEGRAM_API_HASH required")
        return

    channels = channels or CHANNELS
    output_dir = raw_path("telegram", year)
    start = date(year, 1, 1)
    end = date(year, 12, 31)

    session_path = str(output_dir / "session")
    async with TelegramClient(session_path, int(_API_ID), _API_HASH) as client:
        for channel in channels:
            await backfill_channel(client, channel, start, end, output_dir)
            await asyncio.sleep(1)


async def backfill_range(start_year: int = 2020, end_year: int = 2026):
    """Backfill multiple years."""
    for year in range(start_year, end_year + 1):
        await backfill_year(year)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--channel", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.channel:
        asyncio.run(backfill_year(args.year, channels=[args.channel]))
    else:
        asyncio.run(backfill_year(args.year))
