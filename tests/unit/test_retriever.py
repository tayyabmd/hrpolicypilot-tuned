from __future__ import annotations

from datetime import date

import pytest

from policypilot.ingestion.chunker import chunk_document
from policypilot.models.document import DocumentMetadata, DocumentType
from policypilot.retrieval.hybrid_retriever import HybridRetriever
from policypilot.retrieval.vector_store import VectorStore


@pytest.fixture
def populated_store(fake_embedder, sample_handbook_text: str) -> VectorStore:
    vs = VectorStore()
    meta = DocumentMetadata(
        filename="handbook.md",
        sha256="b" * 64,
        doc_type=DocumentType.HANDBOOK,
        version="1.0",
        effective_date=date(2026, 1, 1),
    )
    chunks = chunk_document(sample_handbook_text, meta, doc_id="doc-1")
    vs.add_chunks(chunks)
    return vs


def test_vector_store_dedup(populated_store: VectorStore) -> None:
    assert populated_store.has_document("b" * 64)
    assert not populated_store.has_document("c" * 64)


def test_hybrid_retriever_returns_relevant_chunk(populated_store: VectorStore) -> None:
    retriever = HybridRetriever(vector_store=populated_store)
    results = retriever.retrieve("annual leave entitlement")
    assert results
    assert any("annual leave" in r.text.lower() for r in results)


def test_hybrid_retriever_respects_top_k(populated_store: VectorStore) -> None:
    retriever = HybridRetriever(vector_store=populated_store)
    results = retriever.retrieve("leave", top_k=2)
    assert len(results) <= 2


def test_delete_document_removes_chunks(populated_store: VectorStore) -> None:
    removed = populated_store.delete_document("doc-1")
    assert removed > 0
    assert populated_store.count() == 0
