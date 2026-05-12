"""ChromaDB persistent vector store wrapper.

Encapsulates collection lifecycle, embedding via sentence-transformers,
deduplication by SHA-256, and document-scoped deletion.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from policypilot.config import Settings, get_settings
from policypilot.exceptions import VectorStoreError

if TYPE_CHECKING:
    from policypilot.models.document import DocumentChunk

logger = logging.getLogger(__name__)

_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER: Any = None


def _get_embedder(settings: Settings) -> Any:
    """Lazily build a process-wide sentence-transformer embedder."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            from sentence_transformers import SentenceTransformer  # local import

            logger.info(
                "loading embedding model %s on %s",
                settings.embedding_model,
                settings.embedding_device,
            )
            _EMBEDDER = SentenceTransformer(
                settings.embedding_model, device=settings.embedding_device
            )
    return _EMBEDDER


class VectorStore:
    """Thin, intent-revealing wrapper over a Chroma collection."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=str(self._settings.chroma_persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._settings.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # pragma: no cover
            raise VectorStoreError(f"failed to initialise ChromaDB: {exc}") from exc

    # ------------------------------------------------------------------ writes

    def has_document(self, sha256: str) -> bool:
        """Return ``True`` if a document with this SHA-256 was already ingested."""
        try:
            res = self._collection.get(where={"sha256": sha256}, limit=1)
            return bool(res.get("ids"))
        except Exception as exc:
            raise VectorStoreError(f"sha256 lookup failed: {exc}") from exc

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed and add a batch of chunks. No-op for empty list."""
        if not chunks:
            return
        embedder = _get_embedder(self._settings)
        texts = [c.text for c in chunks]
        try:
            embeddings = embedder.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
        except Exception as exc:
            raise VectorStoreError(f"embedding failed: {exc}") from exc

        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                **c.metadata.to_chroma_metadata(),
                "doc_id": c.doc_id,
                "section": c.section or "",
            }
            for c in chunks
        ]
        try:
            self._collection.add(
                ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
            )
        except Exception as exc:
            raise VectorStoreError(f"chroma add failed: {exc}") from exc
        logger.info(
            "added %d chunks to collection=%s", len(chunks), self._settings.chroma_collection
        )

    def delete_document(self, doc_id: str) -> int:
        """Delete every chunk belonging to ``doc_id``. Returns count removed."""
        try:
            existing = self._collection.get(where={"doc_id": doc_id})
            ids = existing.get("ids", [])
            if not ids:
                return 0
            self._collection.delete(ids=ids)
            logger.info("deleted doc_id=%s chunks=%d", doc_id, len(ids))
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"delete failed: {exc}") from exc

    # ------------------------------------------------------------------ reads

    def query(self, query_text: str, top_k: int) -> list[dict[str, Any]]:
        """Dense similarity search. Returns list of hits sorted by score desc.

        Each hit is a dict with: ``chunk_id``, ``text``, ``metadata``, ``score`` (cosine sim, 0..1).
        """
        embedder = _get_embedder(self._settings)
        try:
            q_emb = embedder.encode(
                [query_text], normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            res = self._collection.query(
                query_embeddings=q_emb,
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"query failed: {exc}") from exc

        hits: list[dict[str, Any]] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            # Chroma returns cosine distance in [0, 2]; similarity = 1 - distance/2 (normalised).
            score = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            hits.append({"chunk_id": cid, "text": doc, "metadata": meta, "score": score})
        return hits

    def all_documents(self) -> list[dict[str, Any]]:
        """List unique ingested documents with summary metadata."""
        try:
            res = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"list failed: {exc}") from exc
        seen: dict[str, dict[str, Any]] = {}
        for meta in res.get("metadatas") or []:
            doc_id = meta.get("doc_id")
            if not doc_id or doc_id in seen:
                continue
            seen[doc_id] = {
                "doc_id": doc_id,
                "filename": meta.get("filename", ""),
                "doc_type": meta.get("doc_type", ""),
                "version": meta.get("version", ""),
                "effective_date": meta.get("effective_date", ""),
                "ingested_at": meta.get("ingested_at", ""),
                "sha256": meta.get("sha256", ""),
            }
        return list(seen.values())

    def all_chunk_texts(self) -> list[tuple[str, str, dict[str, Any]]]:
        """Return ``(chunk_id, text, metadata)`` for every stored chunk.

        Used by BM25 to rebuild its in-memory index.
        """
        try:
            res = self._collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"scan failed: {exc}") from exc
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        return list(zip(ids, docs, metas, strict=False))

    def count(self) -> int:
        """Return the total number of stored chunks."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"count failed: {exc}") from exc
