from __future__ import annotations

from datetime import date

import pytest

from policypilot.audit.logger import AuditLogger
from policypilot.generation.streaming import QueryPipeline
from policypilot.ingestion.chunker import chunk_document
from policypilot.models.audit import AuditEntry, Feedback, RetrievedChunkRecord
from policypilot.models.document import DocumentMetadata, DocumentType
from policypilot.retrieval.hybrid_retriever import HybridRetriever
from policypilot.retrieval.vector_store import VectorStore


@pytest.mark.integration
def test_end_to_end_query_writes_audit_entry(
    fake_embedder, fake_reranker, fake_llm, sample_handbook_text: str
) -> None:
    # 1) ingest
    vs = VectorStore()
    meta = DocumentMetadata(
        filename="handbook.md",
        sha256="d" * 64,
        doc_type=DocumentType.HANDBOOK,
        version="1.0",
        effective_date=date(2026, 1, 1),
    )
    vs.add_chunks(chunk_document(sample_handbook_text, meta, doc_id="doc-1"))

    # 2) build pipeline with stubbed reranker + LLM
    retriever = HybridRetriever(vector_store=vs)
    pipeline = QueryPipeline(retriever=retriever, reranker=fake_reranker, llm=fake_llm)

    # 3) query
    response, chunks = pipeline.answer("How many days of annual leave do I get?")
    assert response.answer
    assert not response.refused
    assert response.citations, "expected at least one citation"
    assert chunks

    # 4) audit
    audit = AuditLogger()
    audit.log(
        AuditEntry(
            user_id="alice",
            question="How many days of annual leave do I get?",
            answer=response.answer,
            refused=response.refused,
            model=response.model,
            response_time_ms=response.response_time_ms,
            retrieved_chunks=[
                RetrievedChunkRecord(
                    chunk_id=c.chunk_id,
                    source=str(c.metadata.get("filename", "?")),
                    score=c.score,
                    snippet=c.text[:200],
                )
                for c in chunks
            ],
            feedback=Feedback.NONE,
        )
    )
    entries = audit.iter_entries(user_id="alice")
    assert len(entries) == 1
    assert "annual leave" in entries[0]["question"].lower()


@pytest.mark.integration
def test_pipeline_refuses_when_no_context(fake_embedder, fake_reranker, fake_llm) -> None:
    vs = VectorStore()  # empty
    retriever = HybridRetriever(vector_store=vs)
    pipeline = QueryPipeline(retriever=retriever, reranker=fake_reranker, llm=fake_llm)

    response, chunks = pipeline.answer("Anything?")
    assert response.refused
    assert chunks == []
