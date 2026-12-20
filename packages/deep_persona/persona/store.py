# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Persona file store — M2b.

Manages the on-disk directory of deep persona JSON files.
One file per persona at: {base_dir}/{cluster}/{persona_id}.json

Also maintains a lightweight index (index.jsonl) for fast metadata queries
without loading full persona files.

Usage:
    store = PersonaStore(Path("output/deep_personas"))
    store.save(persona)
    persona = store.load("abc123-...")
    metas = store.list_by_cluster("upper_egypt")
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Iterator

from .schema import DeepPersona

log = logging.getLogger(__name__)

_INDEX_FILE = "index.jsonl"


class PersonaStore:
    """
    File-based store for DeepPersona objects.

    Directory layout:
        base_dir/
            index.jsonl                  — one JSON line per persona (metadata only)
            greater_cairo/
                {persona_id}.json
            upper_egypt/
                {persona_id}.json
            ...
    """

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ── Write ─────────────────────────────────────────────────────────────────

    def save(self, persona: DeepPersona) -> Path:
        """Save persona to disk and update index. Returns the file path."""
        cluster_dir = self.base_dir / persona.cluster
        cluster_dir.mkdir(exist_ok=True)

        path = cluster_dir / f"{persona.persona_id}.json"
        path.write_text(persona.to_json(), encoding="utf-8")

        self._upsert_index(persona)
        log.debug("Saved persona %s → %s", persona.persona_id[:8], path)
        return path

    def save_batch(self, personas: list[DeepPersona]) -> int:
        """Save multiple personas. Returns count saved."""
        saved = 0
        for p in personas:
            try:
                self.save(p)
                saved += 1
            except Exception as exc:
                log.error("Failed to save persona %s: %s", p.persona_id[:8], exc)
        log.info("Saved %d/%d personas to %s", saved, len(personas), self.base_dir)
        return saved

    # ── Read ──────────────────────────────────────────────────────────────────

    def load(self, persona_id: str) -> Optional[DeepPersona]:
        """Load a persona by ID. Returns None if not found."""
        # Try to find via index first
        meta = self._get_index_entry(persona_id)
        cluster = meta.get("cluster") if meta else None

        candidates = []
        if cluster:
            candidates = [self.base_dir / cluster / f"{persona_id}.json"]
        else:
            # Fallback: search all cluster dirs
            candidates = list(self.base_dir.glob(f"*/{persona_id}.json"))

        for path in candidates:
            if path.exists():
                try:
                    return DeepPersona.from_json(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    log.error("Failed to load %s: %s", path, exc)
        return None

    def load_batch(self, persona_ids: list[str]) -> list[DeepPersona]:
        """Load multiple personas. Skips missing ones."""
        results = []
        for pid in persona_ids:
            p = self.load(pid)
            if p:
                results.append(p)
        return results

    def iter_all(self, cluster: Optional[str] = None) -> Iterator[DeepPersona]:
        """Iterate over all stored personas, optionally filtered by cluster."""
        search_dirs = (
            [self.base_dir / cluster] if cluster else
            [d for d in self.base_dir.iterdir() if d.is_dir()]
        )
        for d in search_dirs:
            for path in sorted(d.glob("*.json")):
                try:
                    yield DeepPersona.from_json(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    log.error("Failed to load %s: %s", path, exc)

    def count(self, cluster: Optional[str] = None) -> int:
        search_dirs = (
            [self.base_dir / cluster] if cluster else
            [d for d in self.base_dir.iterdir() if d.is_dir()]
        )
        return sum(len(list(d.glob("*.json"))) for d in search_dirs if d.exists())

    # ── Metadata index ────────────────────────────────────────────────────────

    def list_metadata(self, cluster: Optional[str] = None) -> list[dict]:
        """Return lightweight metadata for all personas (from index.jsonl)."""
        entries = []
        index_path = self.base_dir / _INDEX_FILE
        if not index_path.exists():
            return []
        for line in index_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if cluster is None or entry.get("cluster") == cluster:
                    entries.append(entry)
            except json.JSONDecodeError:
                continue
        return entries

    def list_by_cluster(self, cluster: str) -> list[dict]:
        return self.list_metadata(cluster=cluster)

    def coverage_report(self) -> dict:
        """Summary of what's in the store."""
        metas = self.list_metadata()
        from collections import Counter
        clusters = Counter(m.get("cluster", "unknown") for m in metas)
        wealth_tiers = Counter(m.get("wealth_tier", "unknown") for m in metas)
        return {
            "total_personas": len(metas),
            "by_cluster": dict(clusters),
            "by_wealth_tier": dict(wealth_tiers),
            "complete_personas": sum(1 for m in metas if m.get("is_complete", False)),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _upsert_index(self, persona: DeepPersona) -> None:
        """Append or update index entry for this persona."""
        index_path = self.base_dir / _INDEX_FILE
        entry = {
            "persona_id": persona.persona_id,
            "cluster": persona.cluster,
            "district_code": persona.district_code,
            "name": persona.name,
            "age": persona.age,
            "gender": persona.gender,
            "religion": persona.religion,
            "wealth_tier": persona.wealth_tier,
            "education": persona.education,
            "political_orientation": persona.political_orientation,
            "is_complete": persona.is_complete(),
            "sections_present": persona.sections_present(),
            "total_tokens": persona.total_tokens(),
            "generated_at": persona.generated_at,
        }
        # Simple append — for large stores, rebuild periodically
        with open(index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _get_index_entry(self, persona_id: str) -> Optional[dict]:
        index_path = self.base_dir / _INDEX_FILE
        if not index_path.exists():
            return None
        for line in index_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                if entry.get("persona_id") == persona_id:
                    return entry
            except json.JSONDecodeError:
                continue
        return None
