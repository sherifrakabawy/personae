# SPDX-License-Identifier: AGPL-3.0-or-later
"""
RAG (Retrieval-Augmented Generation) layer for deep persona files — M5 prep.

Each persona section is embedded as its own chunk so the reaction engine
can retrieve only the slices most relevant to a given stimulus.

Embedding model: paraphrase-multilingual-MiniLM-L12-v2
  - Supports Arabic + English (critical for Egyptian personas with code-switching)
  - Fast, ~50ms per query on CPU
  - 384-dim vectors

ChromaDB: local persistent store at output/persona_chroma/

Usage:
    from packages.deep_persona.persona.rag import PersonaRAG

    # Index personas (one-time, or when new personas are added)
    rag = PersonaRAG()
    rag.index_store(store)          # from PersonaStore
    rag.index_persona(persona)      # or single persona

    # Retrieve relevant sections for a stimulus
    results = rag.retrieve(persona_id="abc-123", query="bread price increase", n=3)
    # Returns list of {section_name, text, score}

    # Get a formatted context block ready to inject into a prompt
    context = rag.context_block(persona_id="abc-123", query="...", n=3)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# Sections in priority order for retrieval
# opinions and emotional_profile are highest value for reaction grounding
_RETRIEVAL_SECTIONS = [
    "opinions",
    "emotional_profile",
    "beliefs",
    "speech_patterns",
    "biography",
    "daily_life",
    "relationships",
    "tastes",
    "media_diet",
    "ambitions",
    "secrets",
    "identity",
]

_DEFAULT_CHROMA_DIR = Path(__file__).parent.parent.parent.parent / "output" / "persona_chroma"
_COLLECTION_NAME = "persona_sections"
_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class PersonaRAG:
    """
    Embedding + retrieval layer over deep persona section texts.

    Sections are stored as individual chunks with metadata:
        persona_id, section_name, cluster, gender, religion, wealth_tier

    This allows retrieval by:
        1. persona_id  — get sections for a specific persona (most common)
        2. demographic filters — get sections across personas matching a profile
    """

    def __init__(self, chroma_dir: Path = None):
        self.chroma_dir = Path(chroma_dir or _DEFAULT_CHROMA_DIR)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = None
        self._collection = None
        self._embedder = None

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _get_client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            log.info("Loading embedding model %s ...", _EMBEDDING_MODEL)
            self._embedder = SentenceTransformer(_EMBEDDING_MODEL)
            log.info("Embedding model loaded.")
        return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_embedder()
        return model.encode(texts, convert_to_numpy=True).tolist()

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_persona(self, persona) -> int:
        """
        Embed and store all sections of a single DeepPersona.
        Returns number of chunks indexed.
        """
        from .schema import DeepPersona
        collection = self._get_collection()

        # Delete any existing chunks for this persona (re-indexing)
        try:
            existing = collection.get(where={"persona_id": persona.persona_id})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
                log.debug("Deleted %d existing chunks for %s", len(existing["ids"]), persona.persona_id[:8])
        except Exception:
            pass

        chunks_text = []
        chunks_ids = []
        chunks_meta = []

        for section_name in _RETRIEVAL_SECTIONS:
            sec = getattr(persona, section_name, None)
            if sec is None or not sec.text:
                continue

            chunk_id = f"{persona.persona_id}::{section_name}"
            # Prefix text with section name so the embedding captures the topic
            text = f"[{section_name}]\n{sec.text}"

            chunks_text.append(text)
            chunks_ids.append(chunk_id)
            chunks_meta.append({
                "persona_id": persona.persona_id,
                "section_name": section_name,
                "cluster": persona.cluster,
                "gender": persona.gender,
                "religion": persona.religion,
                "wealth_tier": persona.wealth_tier,
                "name": persona.name or "",
            })

        if not chunks_text:
            log.warning("No sections to index for persona %s", persona.persona_id[:8])
            return 0

        embeddings = self._embed(chunks_text)
        collection.add(
            ids=chunks_ids,
            embeddings=embeddings,
            documents=chunks_text,
            metadatas=chunks_meta,
        )
        log.info("Indexed %d sections for %s (%s)", len(chunks_text), persona.name or persona.persona_id[:8], persona.cluster)
        return len(chunks_text)

    def index_store(self, store) -> int:
        """Index all personas in a PersonaStore. Returns total chunks indexed."""
        total = 0
        for persona in store.iter_all():
            total += self.index_persona(persona)
        log.info("Total indexed: %d chunks across all personas", total)
        return total

    def index_directory(self, path: Path) -> int:
        """Index all persona JSON files found recursively under path."""
        import glob
        from .schema import DeepPersona
        total = 0
        for f in sorted(glob.glob(str(path / "**/*.json"), recursive=True)):
            try:
                p = DeepPersona.from_json(open(f, encoding="utf-8").read())
                if p.total_tokens() > 0:
                    total += self.index_persona(p)
            except Exception as exc:
                log.warning("Failed to index %s: %s", f, exc)
        return total

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        persona_id: str,
        query: str,
        n: int = 3,
        exclude_sections: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Retrieve the n most relevant sections for this persona given a query.

        Returns list of:
            {"section_name": str, "text": str, "score": float (0-1, higher=more relevant)}
        """
        collection = self._get_collection()
        exclude = set(exclude_sections or [])

        query_embedding = self._embed([query])[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n + len(exclude), 20),  # over-fetch then filter
            where={"persona_id": persona_id},
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            section_name = meta["section_name"]
            if section_name in exclude:
                continue
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score 0-1
            score = 1.0 - (dist / 2.0)
            # Strip the section prefix we added at index time
            text = doc
            if text.startswith(f"[{section_name}]\n"):
                text = text[len(f"[{section_name}]\n"):]
            hits.append({"section_name": section_name, "text": text, "score": round(score, 3)})
            if len(hits) >= n:
                break

        return hits

    def context_block(
        self,
        persona_id: str,
        query: str,
        n: int = 3,
        max_chars_per_section: int = 600,
        exclude_sections: Optional[list[str]] = None,
    ) -> str:
        """
        Return a formatted context block ready to inject into a reaction prompt.

        Format:
            [RETRIEVED CONTEXT — most relevant to: "{query}"]
            --- opinions ---
            <text>
            --- emotional_profile ---
            <text>
        """
        hits = self.retrieve(persona_id, query, n=n, exclude_sections=exclude_sections)
        if not hits:
            return ""

        lines = [f'[RETRIEVED CONTEXT — most relevant to: "{query}"]']
        for hit in hits:
            lines.append(f"--- {hit['section_name']} ---")
            text = hit["text"]
            if len(text) > max_chars_per_section:
                text = text[:max_chars_per_section] + "…"
            lines.append(text)
        return "\n".join(lines)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        collection = self._get_collection()
        count = collection.count()
        return {"total_chunks": count, "collection": _COLLECTION_NAME, "chroma_dir": str(self.chroma_dir)}

    def persona_ids_indexed(self) -> list[str]:
        """Return list of distinct persona_ids currently in the index."""
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        all_meta = collection.get(include=["metadatas"])["metadatas"]
        return list({m["persona_id"] for m in all_meta})
