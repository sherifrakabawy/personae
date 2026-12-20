# SPDX-License-Identifier: AGPL-3.0-or-later
"""PCRRepository: queries the Psychographic Constraint Repository."""
import logging
import pathlib
from typing import Optional

logger = logging.getLogger(__name__)

_PCR_DOMAINS_PATH = pathlib.Path(__file__).parents[4] / "packages" / "pcr" / "domains"

# Attribute key aliases: PCR entries may use canonical names that differ from
# cohort dimension names.  Map cohort attribute keys → PCR demographic keys.
_KEY_ALIASES: dict[str, list[str]] = {
    # PCR key        ← cohort/persona attribute keys that mean the same thing
    "age_band":      ["age_band", "age"],
    "gender":        ["gender"],
    "residence":     ["residence"],
    "education":     ["education", "education_level"],
    "income_quintile": ["income_quintile", "income"],
    "employment_sector": ["employment_sector", "sector"],
    "civic_engagement":  ["civic_engagement"],
    "religious_practice": ["religious_practice", "religion"],
}


class PCRRepository:
    def __init__(self, domains_path: Optional[pathlib.Path] = None):
        self._path = domains_path or _PCR_DOMAINS_PATH
        self._entries: list[dict] = []
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        try:
            import yaml
            for yaml_file in self._path.glob("*.yaml"):
                with open(yaml_file) as f:
                    data = yaml.safe_load(f) or {}
                    self._entries.extend(data.get("entries", []))
        except Exception as exc:
            logger.warning("Could not load PCR entries: %s", exc)
        self._loaded = True
        logger.debug("PCR loaded %d entries from %s", len(self._entries), self._path)

    def query(self, attributes: dict) -> list[dict]:
        """
        Return PCR entries whose demographic conditions match the given attributes.

        Matching rules:
        - Exact string match (case-insensitive) between the entry's demographic
          value and the attribute value, after resolving key aliases.
        - An entry with N demographic keys only matches if ALL N keys match.
        """
        self._load()
        matches: list[dict] = []

        for entry in self._entries:
            demographic = entry.get("demographic", {})
            if not demographic:
                continue

            all_match = True
            for pcr_key, pcr_val in demographic.items():
                # Find which persona attribute keys map to this PCR key
                candidate_keys = _KEY_ALIASES.get(pcr_key, [pcr_key])
                persona_val = None
                for k in candidate_keys:
                    if k in attributes:
                        persona_val = attributes[k]
                        break

                if persona_val is None:
                    all_match = False
                    break

                if str(persona_val).lower() != str(pcr_val).lower():
                    all_match = False
                    break

            if all_match:
                matches.append(entry)

        return matches
