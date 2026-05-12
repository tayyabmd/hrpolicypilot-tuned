"""Hybrid retriever combining dense (BGE+Chroma) and sparse (BM25) search.

Results are fused using Reciprocal Rank Fusion (RRF). The BM25 index is built
on demand from the live vector store and cached until the store changes.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any

from policypilot.config import Settings, get_settings
from policypilot.exceptions import RetrievalError
from policypilot.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with provenance and a fused score."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0


class HybridRetriever:
    """Dense + BM25 retrieval with RRF fusion."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._vs = vector_store or VectorStore(self._settings)
        self._bm25_lock = threading.Lock()
        self._bm25: Any = None
        self._bm25_corpus: list[tuple[str, str, dict[str, Any]]] = []
        self._bm25_built_at_count: int = -1

    # ------------------------------------------------------------------ BM25 cache

    def _ensure_bm25(self) -> None:
        try:
            current_count = self._vs.count()
        except Exception as exc:  # pragma: no cover
            raise RetrievalError(f"vector store count failed: {exc}") from exc
        if self._bm25 is not None and current_count == self._bm25_built_at_count:
            return
        with self._bm25_lock:
            if self._bm25 is not None and current_count == self._bm25_built_at_count:
                return
            try:
                from rank_bm25 import BM25Okapi
            except ImportError as exc:  # pragma: no cover
                raise RetrievalError("rank-bm25 is required for hybrid retrieval") from exc

            self._bm25_corpus = self._vs.all_chunk_texts()
            tokenised = [_tokenize(text) for _, text, _ in self._bm25_corpus]
            self._bm25 = BM25Okapi(tokenised) if tokenised else None
            self._bm25_built_at_count = current_count
            logger.info("rebuilt BM25 index size=%d", len(self._bm25_corpus))

    # ------------------------------------------------------------------ retrieve

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Run hybrid retrieval and return fused, threshold-filtered candidates.

        Args:
            query: Natural-language user question.
            top_k: Number of candidates to return after fusion. Defaults to
                ``settings.top_k``. The dense + sparse pools each retrieve
                ``top_k * 3`` to feed fusion.

        Returns:
            List of ``RetrievedChunk`` ordered by fused score (highest first).
            Hits whose dense score is below ``similarity_threshold`` are
            excluded **unless** the sparse score is non-zero — this keeps
            exact-string matches that the embedder may underweight.
        """
        if not query.strip():
            return []
        k = top_k or self._settings.top_k
        pool = max(k * 3, 10)

        # Dense
        try:
            dense_hits = self._vs.query(query, top_k=pool)
        except Exception as exc:
            raise RetrievalError(f"dense retrieval failed: {exc}") from exc

        # Sparse
        self._ensure_bm25()
        sparse_hits: list[dict[str, Any]] = []
        if self._bm25 is not None and self._bm25_corpus:
            tokenised_q = _tokenize(query)
            scores = self._bm25.get_scores(tokenised_q)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]
            max_score = max(scores) if len(scores) else 0.0
            for idx in ranked:
                if scores[idx] <= 0:
                    continue
                cid, text, meta = self._bm25_corpus[idx]
                sparse_hits.append(
                    {
                        "chunk_id": cid,
                        "text": text,
                        "metadata": meta,
                        "score": float(scores[idx] / max_score) if max_score > 0 else 0.0,
                    }
                )

        # RRF fusion
        rrf_k = 60
        fused: dict[str, RetrievedChunk] = {}
        for rank, hit in enumerate(dense_hits):
            cid = hit["chunk_id"]
            fused[cid] = RetrievedChunk(
                chunk_id=cid,
                text=hit["text"],
                metadata=hit["metadata"],
                score=1.0 / (rrf_k + rank + 1),
                dense_score=hit["score"],
            )
        for rank, hit in enumerate(sparse_hits):
            cid = hit["chunk_id"]
            contrib = 1.0 / (rrf_k + rank + 1)
            if cid in fused:
                fused[cid].score += contrib
                fused[cid].sparse_score = hit["score"]
            else:
                fused[cid] = RetrievedChunk(
                    chunk_id=cid,
                    text=hit["text"],
                    metadata=hit["metadata"],
                    score=contrib,
                    sparse_score=hit["score"],
                )

        # Threshold filter on dense score, with sparse-rescue.
        threshold = self._settings.similarity_threshold
        filtered = [c for c in fused.values() if c.dense_score >= threshold or c.sparse_score > 0.0]
        # Fallback: if everything got filtered, keep top dense hits so we can still answer.
        if not filtered and fused:
            filtered = sorted(fused.values(), key=lambda c: c.dense_score, reverse=True)

        ranked_out = sorted(filtered, key=lambda c: c.score, reverse=True)[:k]
        logger.debug(
            "hybrid retrieve query=%r dense=%d sparse=%d fused=%d returned=%d",
            query,
            len(dense_hits),
            len(sparse_hits),
            len(fused),
            len(ranked_out),
        )
        return ranked_out
