# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
LLM-based meme tagger with content safety filter.

Given a meme image URL, calls Claude vision to extract:
- description, tags, cultural_context, caption suggestions
- content_flags: political | profanity | violence | sexual | hate_speech | sensitive
- is_safe: False → meme is excluded from the feed
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

import anthropic

log = logging.getLogger(__name__)

_CLIENT = anthropic.AsyncAnthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CUSTOM_LLM_API_KEY")
)

# Content flags that cause a meme to be excluded from the feed
_UNSAFE_FLAGS = {"profanity", "sexual", "violence", "hate_speech"}

_TAGGER_SYSTEM = """You are a content analyst for a social-media simulation platform.
You will be shown an image. Return a single JSON object — no markdown, no extra text.

Schema:
{
  "description": "<1–2 sentences: what the image shows and what point/joke it makes>",
  "cultural_context": "<1 sentence: Egyptian cultural relevance, if any>",
  "tags": ["<topic tag>", ...],
  "top_text_suggestion": "<short Arabic caption (عامية مصرية) or empty string>",
  "bottom_text_suggestion": "<short Arabic caption or empty string>",
  "content_flags": ["<flag>", ...],
  "is_safe": true
}

Tag guidelines (use lowercase English):
economy, inflation, food_prices, electricity, housing, traffic, government, politics,
religion, football, marriage, technology, health, humor, nostalgia, daily_life, family,
education, work, immigration, social_media, celebrities, sports, culture, corruption

Content flag guidelines — flag the image if it contains ANY of:
- "political"   : explicit political figures, parties, elections, protests, or anti-government content
- "profanity"   : Arabic or English swear words, slurs, insults in text overlaid on image
- "violence"    : blood, weapons, physical harm, war imagery
- "sexual"      : nudity, sexual content, innuendo
- "hate_speech" : ethnic, religious, or sectarian bigotry
- "sensitive"   : death, self-harm, traumatic events, graphic news

Set "is_safe": false if content_flags contains ANY of: profanity, sexual, violence, hate_speech.
Political content alone does NOT make a meme unsafe — set is_safe: true for political memes
but still add the "political" flag so operators can filter if desired.

If content_flags is empty, set is_safe: true.
"""

_TAGGER_USER = "Analyse this image and return the JSON metadata."


async def tag_meme(image_url: str) -> Optional[dict]:
    """
    Call Claude vision on *image_url* and return parsed tag dict, or None on failure.

    Returned dict keys: description, cultural_context, tags, top_text_suggestion,
    bottom_text_suggestion, content_flags, is_safe
    """
    try:
        msg = await _CLIENT.messages.create(
            model="claude-opus-4-6",
            max_tokens=600,
            system=_TAGGER_SYSTEM,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "url", "url": image_url},
                    },
                    {"type": "text", "text": _TAGGER_USER},
                ],
            }],
        )
        raw = msg.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)

        # Enforce is_safe based on flags even if LLM forgot
        flags = result.get("content_flags") or []
        if any(f in _UNSAFE_FLAGS for f in flags):
            result["is_safe"] = False

        return result
    except Exception as exc:
        log.warning("tag_meme failed for %s: %s", image_url, exc)
        return None


async def tag_meme_batch(
    memes: list[tuple[str, str]],  # list of (meme_id_str, image_url)
    concurrency: int = 8,
) -> dict[str, Optional[dict]]:
    """Tag multiple memes with limited concurrency. Returns {meme_id: tag_dict}."""
    import asyncio

    sem = asyncio.Semaphore(concurrency)
    results: dict[str, Optional[dict]] = {}

    async def _tag_one(meme_id: str, url: str) -> None:
        async with sem:
            results[meme_id] = await tag_meme(url)

    await asyncio.gather(*[_tag_one(mid, url) for mid, url in memes])
    return results
