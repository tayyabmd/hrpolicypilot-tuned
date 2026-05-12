"""End-to-end query pipeline + streaming response handler.

This module orchestrates retrieval, reranking, prompting, and generation,
producing both blocking ``QueryResponse`` objects and streaming token iterators.
Conversation memory keeps the last 5 turns.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING

from policypilot.config import Settings, get_settings
from policypilot.exceptions import LLMUnavailableError
from policypilot.generation.llm_client import LLMClient
from policypilot.generation.prompts import REFUSAL_PHRASE, SYSTEM_PROMPT, build_user_prompt
from policypilot.models.query import Citation, QueryResponse
from policypilot.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from policypilot.retrieval.reranker import Reranker

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_MAX_HISTORY_TURNS = 5


class ConversationMemory:
    """In-memory ring buffer of the last N user/assistant turns."""

    def __init__(self, max_turns: int = _MAX_HISTORY_TURNS) -> None:
        self._buf: deque[dict[str, str]] = deque(maxlen=max_turns * 2)

    def add(self, role: str, content: str) -> None:
        self._buf.append({"role": role, "content": content})

    def messages(self) -> list[dict[str, str]]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()


class QueryPipeline:
    """High-level orchestrator: retrieve -> rerank -> prompt -> generate."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker: Reranker | None = None,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or HybridRetriever(settings=self._settings)
        self._reranker = reranker or Reranker(settings=self._settings)
        self._llm = llm or LLMClient(settings=self._settings)

    # ------------------------------------------------------------------ helpers

    def _retrieve(self, question: str) -> list[RetrievedChunk]:
        candidates = self._retriever.retrieve(question)
        if not candidates:
            return []
        return self._reranker.rerank(question, candidates)

    def _build_messages(
        self, question: str, contexts: list[str], history: list[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history[-_MAX_HISTORY_TURNS * 2 :])
        messages.append({"role": "user", "content": build_user_prompt(question, contexts)})
        return messages

    @staticmethod
    def _extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
        cited_indices: set[int] = set()
        for m in _CITATION_RE.finditer(answer):
            try:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(chunks):
                    cited_indices.add(idx)
            except ValueError:
                continue
        return [
            Citation(
                source=str(
                    chunks[i].metadata.get("filename")
                    or chunks[i].metadata.get("doc_id", "unknown")
                ),
                section=(chunks[i].metadata.get("section") or None) or None,
                page=None,
                snippet=chunks[i].text[:300],
                score=float(chunks[i].score),
            )
            for i in sorted(cited_indices)
        ]

    # ------------------------------------------------------------------ public

    def answer(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> tuple[QueryResponse, list[RetrievedChunk]]:
        """Synchronously answer a question. Returns response + retrieved chunks (for audit)."""
        start = time.perf_counter()
        chunks = self._retrieve(question)
        contexts = [c.text for c in chunks]
        messages = self._build_messages(question, contexts, history)

        try:
            answer_text = self._llm.chat(messages)
        except LLMUnavailableError:
            raise

        refused = REFUSAL_PHRASE in answer_text or not chunks
        citations = self._extract_citations(answer_text, chunks) if not refused else []
        confidence = (
            sum(c.score for c in chunks[: len(citations) or 1]) / max(1, len(citations) or 1)
            if chunks
            else 0.0
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        return (
            QueryResponse(
                answer=answer_text.strip(),
                citations=citations,
                confidence=round(confidence, 3),
                refused=refused,
                model=self._settings.lm_studio_model,
                response_time_ms=elapsed_ms,
            ),
            chunks,
        )

    def stream_answer(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """Stream tokens. Returns ``(token_iterator, chunks_for_citation)``."""
        chunks = self._retrieve(question)
        contexts = [c.text for c in chunks]
        messages = self._build_messages(question, contexts, history)
        return self._llm.chat_stream(messages), chunks
