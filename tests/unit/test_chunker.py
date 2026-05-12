from __future__ import annotations

from datetime import date

from policypilot.ingestion.chunker import chunk_document
from policypilot.models.document import DocumentMetadata, DocumentType


def _meta() -> DocumentMetadata:
    return DocumentMetadata(
        filename="handbook.md",
        sha256="a" * 64,
        doc_type=DocumentType.HANDBOOK,
        version="1.0",
        effective_date=date(2026, 1, 1),
    )


def test_chunker_preserves_section_titles(sample_handbook_text: str) -> None:
    chunks = chunk_document(sample_handbook_text, _meta(), doc_id="d1")
    assert chunks
    sections = {c.section for c in chunks}
    assert any("Annual Leave" in (s or "") for s in sections)
    assert any("Sick Leave" in (s or "") for s in sections)
    assert any("Maternity Leave" in (s or "") for s in sections)


def test_chunker_emits_at_least_one_chunk_per_section(sample_handbook_text: str) -> None:
    chunks = chunk_document(sample_handbook_text, _meta(), doc_id="d1")
    # 3 numbered sections + a preamble
    assert len(chunks) >= 3


def test_chunker_respects_size_bound() -> None:
    text = "# Title\n\n" + ("This is a sentence. " * 800)
    chunks = chunk_document(text, _meta(), doc_id="d1", chunk_size=128, chunk_overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        # rough token estimate: chars / 4
        assert len(c.text) // 4 <= 256  # generous upper bound including section title prefix
