"""Shared ingestion helper used by both apps and the seed script."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from policypilot.exceptions import IngestionError
from policypilot.ingestion.chunker import chunk_document
from policypilot.ingestion.loader import load_document
from policypilot.ingestion.metadata import extract_metadata
from policypilot.models.document import IngestedDocument
from policypilot.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def ingest_path(path: Path, vector_store: VectorStore) -> IngestedDocument | None:
    """Load -> dedup -> chunk -> embed -> store. Returns ``None`` on dedup skip."""
    loaded = load_document(path)
    if vector_store.has_document(loaded.sha256):
        logger.info("skipping already-ingested document %s", path.name)
        return None
    metadata = extract_metadata(loaded.path, loaded.text, loaded.sha256, loaded.page_count)
    doc_id = str(uuid.uuid4())
    chunks = chunk_document(loaded.text, metadata, doc_id)
    if not chunks:
        raise IngestionError(f"no chunks produced for {path.name}")
    vector_store.add_chunks(chunks)
    return IngestedDocument(doc_id=doc_id, metadata=metadata, chunk_count=len(chunks))
