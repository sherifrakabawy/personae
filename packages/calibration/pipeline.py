# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Calibration pipeline — orchestrates data collection, analysis, and register update.

Usage examples:

  # From a manual JSON export:
  from packages.calibration.pipeline import run_calibration
  result = run_calibration(
      country="eg",
      source="export",
      export_path="data/eg_posts.json",
  )

  # From the Facebook Graph API:
  result = run_calibration(
      country="eg",
      source="graph_api",
      page_ids=["AlYoumAlSabee7", "masrawy", "ahram"],
      access_token="EAAxxxxxxx...",
      posts_per_page=200,
  )

  # Dry run — compute metrics but don't write to register:
  result = run_calibration(..., dry_run=True)
  print(result)
"""
from __future__ import annotations

import logging
import pathlib
from typing import Optional

from .analyzer import analyze
from .collector import collect_from_graph_api, load_from_export
from .schema import CalibrationResult

logger = logging.getLogger(__name__)

# Fields that the pipeline is allowed to overwrite in the register.
# Qualitative fields (humor_style, formality, etc.) are never touched.
_QUANTITATIVE_FIELDS = (
    "react_rate",
    "comment_rate",
    "reply_rate",
    "emoji_weights",
)

# Qualitative signals — presented to the researcher for review but NOT
# automatically written to the register (require human judgment).
_QUALITATIVE_SIGNALS = (
    "code_switch_rate",
    "avg_comment_length_words",
    "top_openers",
    "avoid_openers",
)


def run_calibration(
    country: str,
    source: str,
    # Manual export options
    export_path: Optional[str | pathlib.Path] = None,
    # Graph API options
    page_ids: Optional[list[str]] = None,
    access_token: Optional[str] = None,
    posts_per_page: int = 200,
    # Pipeline options
    min_posts: int = 10,
    dry_run: bool = False,
    update_avoid_openers: bool = False,
) -> Optional[CalibrationResult]:
    """
    Run the full calibration pipeline for a country.

    Collects data → analyzes metrics → updates the CulturalRegister JSON.

    Args:
        country:              ISO country code (e.g. "eg", "ma", "sa").
        source:               "export" | "graph_api"
        export_path:          Path to JSON export file (required if source="export").
        page_ids:             Facebook page IDs/usernames (required if source="graph_api").
        access_token:         Facebook App token (required if source="graph_api").
        posts_per_page:       Posts to fetch per page (Graph API only).
        min_posts:            Minimum posts required for calibration.
        dry_run:              If True, compute metrics but don't write to register.
        update_avoid_openers: If True, also update avoid_openers in the register
                              from the measured data (default False — needs review).

    Returns:
        CalibrationResult with computed metrics, or None if insufficient data.
    """
    # ── Collect ───────────────────────────────────────────────────────────────
    if source == "export":
        if not export_path:
            raise ValueError("export_path is required when source='export'")
        posts = load_from_export(export_path)

    elif source == "graph_api":
        if not page_ids or not access_token:
            raise ValueError("page_ids and access_token are required when source='graph_api'")
        posts = collect_from_graph_api(
            page_ids=page_ids,
            access_token=access_token,
            posts_per_page=posts_per_page,
        )

    else:
        raise ValueError(f"Unknown source '{source}'. Use 'export' or 'graph_api'.")

    # ── Analyze ───────────────────────────────────────────────────────────────
    result = analyze(posts, country=country, source=source, min_posts=min_posts)
    if result is None:
        logger.warning("Calibration aborted — insufficient data.")
        return None

    _log_result(result, update_avoid_openers)

    if dry_run:
        logger.info("Dry run — register not updated.")
        return result

    # ── Update register ───────────────────────────────────────────────────────
    _apply_to_register(result, update_avoid_openers=update_avoid_openers)
    logger.info("Register for '%s' updated successfully.", country)
    return result


def _apply_to_register(result: CalibrationResult, update_avoid_openers: bool = False) -> None:
    """Write quantitative fields from CalibrationResult into the country's register JSON."""
    import sys, pathlib as _pl
    _monorepo = _pl.Path(__file__).parents[2]
    if str(_monorepo) not in sys.path:
        sys.path.insert(0, str(_monorepo))

    from packages.persona_core.register import load_register, save_register

    reg = load_register(result.country)

    # Overwrite quantitative fields
    reg.emoji_weights = result.emoji_weights
    reg.comment_rate  = result.comment_rate
    reg.reply_rate    = result.reply_rate
    # react_rate is often unavailable (no reach data) — only update if measured
    if result.react_rate is not None:
        reg.react_rate = result.react_rate

    # Optionally update avoid_openers (requires researcher approval)
    if update_avoid_openers and result.avoid_openers:
        # Merge new openers with existing, deduplicate
        existing = set(reg.avoid_openers or [])
        reg.avoid_openers = list(existing | set(result.avoid_openers))

    reg.calibrated         = True
    reg.calibration_source = result.source

    save_register(reg)


def _log_result(result: CalibrationResult, include_qualitative: bool = True) -> None:
    """Log calibration metrics for researcher review."""
    logger.info("=" * 60)
    logger.info("CALIBRATION RESULT — %s", result.country.upper())
    logger.info("=" * 60)
    logger.info("Source:      %s", result.source)
    logger.info("Posts:       %d", result.n_posts)
    logger.info("Comments:    %d", result.n_comments)
    logger.info("Reactions:   %d", result.n_reactions)
    logger.info("")
    logger.info("── Quantitative (written to register) ──")
    logger.info("Emoji weights:")
    for emoji, weight in result.emoji_weights.items():
        bar = "█" * int(weight * 30)
        logger.info("  %-8s %s %.1f%%", emoji, bar, weight * 100)
    if result.react_rate is not None:
        logger.info("React rate:   %.1f%%", result.react_rate * 100)
    logger.info("Comment rate: %.3f comments/reaction", result.comment_rate)
    logger.info("Reply rate:   %.1f%%", result.reply_rate * 100)
    logger.info("")
    logger.info("── Qualitative signals (for researcher review) ──")
    logger.info("Code-switch rate: %.1f%%", result.code_switch_rate * 100)
    logger.info("Avg comment len:  %.1f words", result.avg_comment_length_words)
    logger.info("Top openers:")
    for word, count in result.top_openers[:10]:
        logger.info("  %-20s %d", word, count)
    if result.avoid_openers:
        logger.info("Suggested avoid_openers: %s", result.avoid_openers)
    logger.info("=" * 60)
