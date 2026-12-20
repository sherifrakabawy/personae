# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Data collectors — produce lists of PostSample from two sources:

  1. Facebook Graph API  (live, requires app access token)
  2. Manual JSON export  (offline, no credentials)

Both return List[PostSample] so the analyzer is source-agnostic.
"""
from __future__ import annotations

import json
import logging
import pathlib
import time
from typing import Optional

from .schema import CommentSample, PostSample

logger = logging.getLogger(__name__)

# ── Manual JSON export collector ──────────────────────────────────────────────

def load_from_export(path: str | pathlib.Path) -> list[PostSample]:
    """
    Load PostSamples from a JSON file.

    The file must be a JSON array of objects matching the PostSample schema:

        [
          {
            "id": "...",
            "message": "Post text",
            "reactions": {"like": 10, "love": 5, "haha": 2, "wow": 1, "sad": 0, "angry": 0},
            "comments": [
              {
                "message": "Comment text",
                "replies": [{"message": "Reply text"}]
              }
            ]
          },
          ...
        ]

    Missing fields default to empty.  Extra fields are ignored.

    Args:
        path: Path to the JSON export file.

    Returns:
        List of PostSample objects.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found: {path}")

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(f"Export file must be a JSON array, got {type(raw)}")

    posts = []
    for i, item in enumerate(raw):
        try:
            comments = [
                CommentSample(
                    text=c.get("message", ""),
                    reply_count=len(c.get("replies", [])),
                    replies=[
                        CommentSample(text=r.get("message", ""))
                        for r in c.get("replies", [])
                        if r.get("message")
                    ],
                )
                for c in item.get("comments", [])
                if c.get("message")
            ]
            posts.append(PostSample(
                id        = str(item.get("id", f"post_{i}")),
                message   = item.get("message", ""),
                reactions = {
                    k: int(item.get("reactions", {}).get(k, 0))
                    for k in ("like", "love", "haha", "wow", "sad", "angry")
                },
                comments  = comments,
            ))
        except Exception as e:
            logger.warning("Skipping malformed post at index %d: %s", i, e)

    logger.info("Loaded %d posts from %s", len(posts), path)
    return posts


# ── Facebook Graph API collector ──────────────────────────────────────────────

_GRAPH_BASE = "https://graph.facebook.com/v19.0"

_REACTION_FIELDS = (
    "reactions.type(LIKE).limit(0).summary(total_count).as(like)"
    ",reactions.type(LOVE).limit(0).summary(total_count).as(love)"
    ",reactions.type(HAHA).limit(0).summary(total_count).as(haha)"
    ",reactions.type(WOW).limit(0).summary(total_count).as(wow)"
    ",reactions.type(SAD).limit(0).summary(total_count).as(sad)"
    ",reactions.type(ANGRY).limit(0).summary(total_count).as(angry)"
)

_COMMENT_FIELDS = (
    "comments.limit(100){message,comments.limit(20){message}}"
)


def collect_from_graph_api(
    page_ids: list[str],
    access_token: str,
    posts_per_page: int = 100,
    delay_seconds: float = 0.5,
) -> list[PostSample]:
    """
    Collect PostSamples from public Facebook pages via the Graph API.

    Requires a valid Facebook App access token with the following permissions:
        - pages_read_engagement  (for reaction counts)
        - public_content         (for public page posts and comments)

    Note: Personal profiles are not accessible.  Public pages only.

    Args:
        page_ids:        List of Facebook Page IDs or usernames.
        access_token:    Facebook App access token.
        posts_per_page:  How many posts to fetch per page (max 100).
        delay_seconds:   Delay between API calls to avoid rate limiting.

    Returns:
        List of PostSample objects.
    """
    try:
        import httpx
    except ImportError:
        raise ImportError(
            "httpx is required for Graph API collection. "
            "Install with: pip install httpx"
        )

    posts: list[PostSample] = []

    with httpx.Client(timeout=30.0) as client:
        for page_id in page_ids:
            logger.info("Collecting posts from page: %s", page_id)
            url = f"{_GRAPH_BASE}/{page_id}/posts"
            params = {
                "fields": f"id,message,{_REACTION_FIELDS},{_COMMENT_FIELDS}",
                "limit": min(posts_per_page, 100),
                "access_token": access_token,
            }

            page_posts = 0
            next_url: Optional[str] = url

            while next_url and page_posts < posts_per_page:
                try:
                    if next_url == url:
                        resp = client.get(url, params=params)
                    else:
                        resp = client.get(next_url)

                    resp.raise_for_status()
                    data = resp.json()

                    if "error" in data:
                        logger.error("Graph API error for %s: %s", page_id, data["error"])
                        break

                    for item in data.get("data", []):
                        post = _parse_graph_post(item)
                        if post:
                            posts.append(post)
                            page_posts += 1

                    # Pagination
                    next_url = data.get("paging", {}).get("next")
                    time.sleep(delay_seconds)

                except Exception as e:
                    logger.error("Failed to fetch from %s: %s", page_id, e)
                    break

            logger.info("Collected %d posts from page %s", page_posts, page_id)

    logger.info("Total posts collected: %d", len(posts))
    return posts


def _parse_graph_post(item: dict) -> Optional[PostSample]:
    """Parse a single Graph API post object into a PostSample."""
    try:
        reactions = {
            key: item.get(key, {}).get("summary", {}).get("total_count", 0)
            for key in ("like", "love", "haha", "wow", "sad", "angry")
        }

        comments = []
        for c in item.get("comments", {}).get("data", []):
            msg = c.get("message", "").strip()
            if not msg:
                continue
            replies = [
                CommentSample(text=r["message"].strip())
                for r in c.get("comments", {}).get("data", [])
                if r.get("message", "").strip()
            ]
            comments.append(CommentSample(
                text         = msg,
                reply_count  = len(replies),
                replies      = replies,
            ))

        return PostSample(
            id        = item["id"],
            message   = item.get("message", "").strip(),
            reactions = reactions,
            comments  = comments,
        )
    except Exception as e:
        logger.warning("Failed to parse Graph API post %s: %s", item.get("id"), e)
        return None
