"""Section-aware chunking.

Markdown headers are honoured first so policy clauses are not split mid-rule.
Long sections fall back to a sentence-aware splitter sized at ``CHUNK_SIZE``.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

from policypilot.config import get_settings
from policypilot.models.document import DocumentChunk, DocumentMetadata

logger = logging.getLogger(__name__)

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class _Section:
    title: str
    body: str
    level: int


def _split_markdown_sections(text: str) -> list[_Section]:
    """Split markdown into sections by header lines, preserving order."""
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        return [_Section(title="(document)", body=text.strip(), level=1)]

    sections: list[_Section] = []
    # Preamble before first header
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(_Section(title="(preamble)", body=preamble, level=1))

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append(_Section(title=m.group(2).strip(), body=body, level=len(m.group(1))))
    return sections


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _approx_token_count(s: str) -> int:
    """Rough token estimate: 1 token ≈ 4 characters of English text."""
    return max(1, len(s) // 4)


def _sentence_split(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Group sentences into windows that fit ``max_tokens`` with token overlap."""
    sentences = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
    if not sentences:
        return []

    windows: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        st = _approx_token_count(sent)
        if current and current_tokens + st > max_tokens:
            windows.append(" ".join(current))
            # build overlap tail
            tail: list[str] = []
            tail_tokens = 0
            for s in reversed(current):
                t = _approx_token_count(s)
                if tail_tokens + t > overlap_tokens:
                    break
                tail.insert(0, s)
                tail_tokens += t
            current = tail
            current_tokens = tail_tokens
        current.append(sent)
        current_tokens += st

    if current:
        windows.append(" ".join(current))
    return windows


def chunk_document(
    text: str,
    metadata: DocumentMetadata,
    doc_id: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split a document into header-aware, size-bounded chunks.

    Args:
        text: Full document text.
        metadata: Document metadata to attach to every chunk.
        doc_id: Stable document identifier.
        chunk_size: Override for ``CHUNK_SIZE`` setting (token approximation).
        chunk_overlap: Override for ``CHUNK_OVERLAP`` setting.

    Returns:
        Ordered list of ``DocumentChunk``.
    """
    settings = get_settings()
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    chunks: list[DocumentChunk] = []
    for section in _split_markdown_sections(text):
        if not section.body:
            continue

        if _approx_token_count(section.body) <= size:
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    text=f"{section.title}\n\n{section.body}".strip(),
                    section=section.title,
                    metadata=metadata,
                )
            )
            continue

        for window in _sentence_split(section.body, size, overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    text=f"{section.title}\n\n{window}".strip(),
                    section=section.title,
                    metadata=metadata,
                )
            )

    logger.info("chunked doc_id=%s chunks=%d", doc_id, len(chunks))
    return chunks
