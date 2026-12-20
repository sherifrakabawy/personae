# SPDX-License-Identifier: AGPL-3.0-or-later
"""
LLM fallback for missing district data.

Only used when:
  1. A field has no public data source
  2. The LLM is explicitly asked to cite a specific named source
  3. The result is tagged LLM_SOURCED (not FLAGGED) only if a verifiable
     source is provided

Rules enforced:
  - LLM must provide: value + source_name + source_year + confidence
  - If source is vague ("various sources", "general knowledge") → FLAGGED
  - If source is specific and plausible → LLM_SOURCED
  - If confidence < 0.5 → FLAGGED regardless
  - All LLM-filled fields are logged for human review

Usage:
    filler = LLMDistrictFiller(api_key=..., model=...)
    fields = await filler.fill_missing(district_name, missing_fields)
    # Returns dict of field_name -> DataField
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

log = logging.getLogger(__name__)

# Sources considered specific enough to be LLM_SOURCED rather than FLAGGED
TRUSTED_SOURCE_PATTERNS = [
    r"capmas",
    r"world bank",
    r"ministry of education",
    r"ministry of health",
    r"mcit",                              # Ministry of Communications and IT
    r"eehc|egyptian electricity",
    r"emis|education management information",
    r"demographic.*health.*survey|dhs",
    r"arab barometer",
    r"unicef",
    r"who\b|world health organization",
    r"ilo\b|international labour",
    r"pew research",
    r"un\b|united nations",
    r"afrobarometer",
    r"openstreetmap|osm",
    r"nswc|national solid waste",
    r"egypt.*statistical.*yearbook",
    r"survey.*income.*expenditure|hiecs",
]

_TRUSTED_RE = re.compile("|".join(TRUSTED_SOURCE_PATTERNS), re.IGNORECASE)


def _is_trusted_source(source_str: str) -> bool:
    return bool(_TRUSTED_RE.search(source_str))


_FILL_PROMPT = """You are a data research assistant specializing in Egyptian demographic statistics.

I need data for the Egyptian district: {district_name} ({district_type}, {governorate})

For each field below, provide:
1. Your best estimate of the value
2. The specific named source (must be a real organization or publication)
3. The year the data is from
4. Your confidence (0.0 to 1.0)

If you do not know a specific named source, say source: "unknown" and confidence: 0.1

Fields needed:
{fields_list}

Respond in JSON:
{{
  "fields": {{
    "field_name": {{
      "value": <number or string>,
      "source": "<specific organization/publication name>",
      "year": <4-digit year>,
      "confidence": <0.0-1.0>,
      "notes": "<any caveats>"
    }},
    ...
  }}
}}

IMPORTANT: Only cite sources you are confident exist. Do not invent source names.
For Egypt-specific data, prefer: CAPMAS, Ministry of Education EMIS, Ministry of Health,
MCIT Egypt, World Bank Egypt, UNICEF Egypt, WHO Egypt, Egyptian Electricity Holding Company.
"""


class LLMDistrictFiller:
    """
    Fills missing district profile fields using LLM with source validation.
    """

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6"):
        self.api_key = api_key
        self.model = model

    async def fill_missing(
        self,
        district_name: str,
        district_type: str,
        governorate: str,
        missing_fields: list[str],
        field_descriptions: Optional[dict[str, str]] = None,
    ) -> dict:
        """
        Fill missing fields for a district.

        Returns dict of field_name -> DataField
        """
        from .schema import DataField, Reliability

        if not missing_fields:
            return {}

        descriptions = field_descriptions or {}
        fields_list = "\n".join(
            f"- {f}: {descriptions.get(f, 'numeric or categorical value')}"
            for f in missing_fields
        )

        prompt = _FILL_PROMPT.format(
            district_name=district_name,
            district_type=district_type,
            governorate=governorate,
            fields_list=fields_list,
        )

        try:
            import litellm
            resp = await litellm.acompletion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=2000,
                api_key=self.api_key,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content
            data = json.loads(raw)
        except Exception as exc:
            log.warning("LLM fallback failed for %s: %s", district_name, exc)
            return {
                f: DataField.missing(notes=f"LLM call failed: {exc}")
                for f in missing_fields
            }

        results = {}
        fields_data = data.get("fields", {})

        for field_name in missing_fields:
            if field_name not in fields_data:
                results[field_name] = DataField.missing(notes="LLM did not return this field")
                continue

            fd = fields_data[field_name]
            value = fd.get("value")
            source = str(fd.get("source", "unknown"))
            year = int(fd.get("year", 0))
            confidence = float(fd.get("confidence", 0.0))
            notes = fd.get("notes", "")

            if value is None:
                results[field_name] = DataField.missing(notes="LLM returned null")
                continue

            # Determine reliability based on source quality and confidence
            if source.lower() in ("unknown", "", "general knowledge", "various sources"):
                reliability = Reliability.FLAGGED
                notes = f"LLM: no specific source provided. {notes}"
            elif not _is_trusted_source(source):
                reliability = Reliability.FLAGGED
                notes = f"LLM: source '{source}' not in trusted list. {notes}"
            elif confidence < 0.5:
                reliability = Reliability.FLAGGED
                notes = f"LLM: low confidence ({confidence:.1f}). Source: {source}. {notes}"
            else:
                reliability = Reliability.LLM_SOURCED
                notes = f"LLM synthesis. Source: {source}. Confidence: {confidence:.1f}. {notes}"

            results[field_name] = DataField(
                value=value,
                reliability=reliability,
                source=source,
                year=year,
                notes=notes.strip(),
            )

            log.info(
                "LLM fill: %s.%s = %s [%s] (source: %s, conf: %.1f)",
                district_name, field_name, value,
                reliability.value, source, confidence,
            )

        return results

    async def fill_all_missing_in_profile(self, profile, api_key: str = None) -> None:
        """
        Scan a DistrictProfile for MISSING fields and attempt to fill them.
        Modifies profile in-place.
        """
        from .schema import DataField, Reliability

        missing = []
        for fname, fval in profile.__dict__.items():
            if isinstance(fval, DataField) and fval.reliability == Reliability.MISSING:
                missing.append(fname)

        if not missing:
            log.info("No missing fields in %s", profile.name_en)
            return

        log.info("Filling %d missing fields for %s via LLM", len(missing), profile.name_en)

        filled = await self.fill_missing(
            district_name=profile.name_en,
            district_type=profile.unit_type,
            governorate=profile.governorate_name_en,
            missing_fields=missing,
        )

        for fname, df in filled.items():
            setattr(profile, fname, df)
