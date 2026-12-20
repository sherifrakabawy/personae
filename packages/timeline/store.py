# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M4 Timeline Storage — JSONL per-persona per-month files.

Layout:
  output/timeline/{persona_id[:8]}/2026-04.jsonl

Each line is a JSON-serialized DayRecord.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .schema import DayRecord

log = logging.getLogger(__name__)


class TimelineStore:
    """Read/write DayRecords to JSONL files."""

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir

    def _path(self, persona_id: str, year_month: str) -> Path:
        """Get file path for a persona's month file."""
        prefix = persona_id[:8]
        return self.base_dir / prefix / f"{year_month}.jsonl"

    def write(self, record: DayRecord) -> None:
        """Append a DayRecord to the appropriate month file."""
        year_month = record.date[:7]  # "2026-04"
        path = self._path(record.persona_id, year_month)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(record.to_json_line() + "\n")

    def write_batch(self, records: list[DayRecord]) -> None:
        """Write multiple records efficiently (grouped by file)."""
        by_file: dict[Path, list[DayRecord]] = {}
        for r in records:
            year_month = r.date[:7]
            path = self._path(r.persona_id, year_month)
            by_file.setdefault(path, []).append(r)

        for path, recs in by_file.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                for r in recs:
                    f.write(r.to_json_line() + "\n")

    def read_day(self, persona_id: str, target_date: str) -> Optional[DayRecord]:
        """Read a specific day's record for a persona."""
        year_month = target_date[:7]
        path = self._path(persona_id, year_month)
        if not path.exists():
            return None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("date") == target_date:
                return DayRecord.from_dict(d)
        return None

    def read_range(self, persona_id: str, start: str, end: str) -> list[DayRecord]:
        """Read all records for a persona in a date range (inclusive)."""
        records = []
        # Collect all relevant month files
        from datetime import date as _date
        s = _date.fromisoformat(start)
        e = _date.fromisoformat(end)
        months = set()
        # Use first-of-month to avoid day overflow issues
        d = s.replace(day=1)
        e_month = e.replace(day=1)
        while d <= e_month:
            months.add(d.strftime("%Y-%m"))
            if d.month == 12:
                d = d.replace(year=d.year + 1, month=1)
            else:
                d = d.replace(month=d.month + 1)

        for ym in sorted(months):
            path = self._path(persona_id, ym)
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if start <= rec.get("date", "") <= end:
                    records.append(DayRecord.from_dict(rec))

        return sorted(records, key=lambda r: r.date)

    def last_record(self, persona_id: str) -> Optional[DayRecord]:
        """Get the most recent DayRecord for a persona."""
        prefix = persona_id[:8]
        persona_dir = self.base_dir / prefix
        if not persona_dir.exists():
            return None

        # Find latest month file
        month_files = sorted(persona_dir.glob("*.jsonl"), reverse=True)
        for mf in month_files:
            lines = mf.read_text(encoding="utf-8").strip().splitlines()
            if lines:
                return DayRecord.from_dict(json.loads(lines[-1]))
        return None

    def has_day(self, persona_id: str, target_date: str) -> bool:
        """Check if a day record already exists (for idempotent runs)."""
        return self.read_day(persona_id, target_date) is not None
