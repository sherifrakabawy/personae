# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
RDRRepository: loads and queries the Response Distribution Repository.

Usage:
    from packages.rdr.repository import RDRRepository

    repo = RDRRepository()
    matches = repo.query(
        question_topic="trust in national government",
        country_iso="NG",
        demographic_filter={"age_band": "18-34"},
    )
    # Returns list[RDREntry], best match first.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from packages.rdr.schema import RDREntry, RDRDistribution

logger = logging.getLogger(__name__)

_DOMAINS_DIR = Path(__file__).parent / "domains"


class RDRRepository:
    """Loads all YAML domain files and provides fuzzy query access."""

    def __init__(self, domains_dir: Optional[Path] = None):
        self._dir = domains_dir or _DOMAINS_DIR
        self._entries: list[RDREntry] = []
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        for yaml_path in sorted(self._dir.rglob("*.yaml")):
            try:
                with open(yaml_path) as f:
                    raw = yaml.safe_load(f)
                for raw_entry in raw.get("entries", []):
                    dist_data = raw_entry.pop("distribution", {})
                    dist = RDRDistribution(**dist_data)
                    entry = RDREntry(distribution=dist, **raw_entry)
                    self._entries.append(entry)
            except Exception as exc:
                logger.warning("RDR: failed to load %s: %s", yaml_path.name, exc)
        self._loaded = True
        logger.info("RDR: loaded %d entries from %s", len(self._entries), self._dir)

    def query(
        self,
        question_topic: str,
        question_type: Optional[str] = None,
        country_iso: Optional[str] = None,
        demographic_filter: Optional[dict] = None,
    ) -> list[RDREntry]:
        """
        Return matching RDR entries, ordered by specificity (best match first).

        Matching rules:
        1. Topic keyword overlap (at least one word must match)
        2. If country_iso provided: prefer country-specific entries, fall back to global
        3. If demographic_filter provided: prefer entries whose demographic_filter
           is a subset of the query filter
        4. If question_type provided: must match exactly (or entry has no type constraint)
        """
        self._load()

        topic_words = set(question_topic.lower().split())

        candidates: list[tuple[int, RDREntry]] = []

        for entry in self._entries:
            # --- Topic match ---
            entry_topic_words = set(entry.question_topic.lower().split())
            overlap = len(topic_words & entry_topic_words)
            if overlap == 0:
                continue

            # --- Question type filter ---
            if question_type and entry.question_type != question_type:
                continue

            # --- Specificity scoring ---
            score = overlap * 10

            # Country match: +20 for exact, +0 for global (null), -5 for different country
            if entry.country_iso is None:
                score += 0
            elif entry.country_iso == country_iso:
                score += 20
            else:
                continue  # Different country — exclude

            # Demographic filter match
            if entry.demographic_filter:
                if demographic_filter:
                    # Check how many demographic constraints match
                    matching = sum(
                        1 for k, v in entry.demographic_filter.items()
                        if demographic_filter.get(k) == v
                    )
                    if matching == len(entry.demographic_filter):
                        score += matching * 5
                    else:
                        score -= 10  # Entry has demographic constraint we can't satisfy
                else:
                    score -= 5  # Entry has filter but we have no filter — less relevant

            candidates.append((score, entry))

        # Sort by score descending
        candidates.sort(key=lambda x: -x[0])
        return [e for _, e in candidates]

    def get_calibration_target(
        self,
        question_topic: str,
        question_type: str,
        country_iso: Optional[str] = None,
    ) -> Optional[RDREntry]:
        """
        Return the single best-matching RDR entry for calibration.
        Returns None if no match found.
        """
        results = self.query(
            question_topic=question_topic,
            question_type=question_type,
            country_iso=country_iso,
        )
        return results[0] if results else None

    @property
    def all_entries(self) -> list[RDREntry]:
        self._load()
        return list(self._entries)
