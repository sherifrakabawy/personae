# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""
WorldStateService: provides world state context for agent prompts.

Snapshot lookup order:
1. DB-persisted snapshot (by ID, for reproducibility)
2. Static fixture (for local dev / testing)
3. LLM synthesis (live, when ENABLE_LIVE_SENTIMENT=true)
"""
import json
import logging
import os
import pathlib
from typing import Optional

logger = logging.getLogger(__name__)

_FIXTURE_PATH = (
    pathlib.Path(__file__).parents[4]
    / "packages" / "wss" / "fixtures" / "snapshot_2026_04.json"
)


class WorldStateService:

    async def get_snapshot(
        self, snapshot_id: Optional[object], session
    ) -> Optional[dict]:
        """
        Return the country_data dict for a snapshot.
        Callers use country_data[iso_code] to get a CountryState-shaped dict.
        """
        if snapshot_id:
            from personae.db.models import WorldStateSnapshot
            import uuid
            snap = await session.get(WorldStateSnapshot, uuid.UUID(str(snapshot_id)))
            if snap:
                return snap.country_data

        return self._load_fixture()

    def _load_fixture(self) -> Optional[dict]:
        try:
            with open(_FIXTURE_PATH) as f:
                data = json.load(f)
            return data.get("country_data")
        except Exception as exc:
            logger.warning("Could not load WSS fixture: %s", exc)
            return None

    async def synthesise_sentiment(
        self,
        country_iso: str,
        country_name: str,
        structural_context: Optional[dict] = None,
        headlines: Optional[list[str]] = None,
        llm_config: Optional[dict] = None,
    ) -> dict:
        """
        Call the LLM synthesis fetcher to generate segment sentiments for a country.
        Returns a dict keyed by segment_key.

        Only called when ENABLE_LIVE_SENTIMENT=true or explicitly requested.
        """
        import sys
        sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
        from packages.wss.fetchers.llm_synthesis import synthesise_country_sentiments

        return await synthesise_country_sentiments(
            country_iso=country_iso,
            country_name=country_name,
            structural_context=structural_context,
            headlines=headlines,
            llm_config=llm_config,
        )

    def get_segment_sentiment(
        self, country_data: dict, country_iso: str, persona_attributes: dict
    ) -> Optional[dict]:
        """
        Look up the best-matching segment sentiment for a persona.
        Returns the SegmentSentiment dict or None.
        """
        country = country_data.get(country_iso, {})
        if not country:
            return None

        # country may be a dict (from JSON) or a CountryState object
        if hasattr(country, "segment_sentiments"):
            segments = country.segment_sentiments
        else:
            segments = country.get("segment_sentiments", {})

        if not segments:
            return None

        import sys
        sys.path.insert(0, str(pathlib.Path(__file__).parents[4]))
        from packages.wss.segment_matcher import match_segment

        return match_segment(persona_attributes, segments)
