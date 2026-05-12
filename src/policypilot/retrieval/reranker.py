"""Cross-encoder re-ranker for precision boosting on top-k candidates."""

from __future__ import annotations

import logging
import threading
from typing import Any

from policypilot.config import Settings, get_settings
from policypilot.exceptions import RetrievalError
from policypilot.retrieval.hybrid_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker:
    """Cross-encoder re-ranker (BAAI/bge-reranker-base by default)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.Lock()
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder

                    logger.info("loading reranker %s", self._settings.reranker_model)
                    self._model = CrossEncoder(
                        self._settings.reranker_model, device=self._settings.embedding_device
                    )
                except Exception as exc:  # pragma: no cover
                    raise RetrievalError(f"failed to load reranker: {exc}") from exc
        return self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int | None = None
    ) -> list[RetrievedChunk]:
        """Re-score candidates with a cross-encoder and return the top ``top_n``.

        Args:
            query: User question.
            candidates: Output of ``HybridRetriever.retrieve``.
            top_n: Number of chunks to keep. Defaults to ``settings.rerank_top_n``.

        Returns:
            Re-ordered candidates, truncated to ``top_n``. Each chunk's
            ``score`` is replaced with the cross-encoder relevance score
            normalised to [0, 1] via sigmoid.
        """
        if not candidates:
            return []
        n = top_n or self._settings.rerank_top_n
        model = self._ensure_model()

        pairs = [(query, c.text) for c in candidates]
        try:
            raw_scores = model.predict(pairs, show_progress_bar=False)
        except Exception as exc:  # pragma: no cover
            raise RetrievalError(f"reranker predict failed: {exc}") from exc

        import math

        for c, s in zip(candidates, raw_scores, strict=True):
            c.score = 1.0 / (1.0 + math.exp(-float(s)))  # sigmoid

        ordered = sorted(candidates, key=lambda c: c.score, reverse=True)[:n]
        logger.debug("reranked %d -> %d", len(candidates), len(ordered))
        return ordered
