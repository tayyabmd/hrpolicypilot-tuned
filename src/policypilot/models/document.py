"""Document-domain Pydantic models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(str, Enum):
    """High-level classification used to scope retrieval and reporting."""

    HANDBOOK = "handbook"
    POLICY = "policy"
    SOP = "sop"
    CODE_OF_CONDUCT = "code_of_conduct"
    OTHER = "other"


class DocumentMetadata(BaseModel):
    """Descriptive metadata extracted from a source document."""

    model_config = ConfigDict(frozen=True)

    filename: str
    sha256: str = Field(min_length=64, max_length=64)
    doc_type: DocumentType = DocumentType.OTHER
    version: str | None = None
    effective_date: date | None = None
    department: str | None = None
    page_count: int | None = Field(default=None, ge=0)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Render to a flat dict suitable for ChromaDB metadata storage."""
        return {
            "filename": self.filename,
            "sha256": self.sha256,
            "doc_type": self.doc_type.value,
            "version": self.version or "",
            "effective_date": self.effective_date.isoformat() if self.effective_date else "",
            "department": self.department or "",
            "page_count": self.page_count if self.page_count is not None else -1,
            "ingested_at": self.ingested_at.isoformat(),
        }


class DocumentChunk(BaseModel):
    """A single retrievable unit of a document."""

    model_config = ConfigDict(frozen=False)

    chunk_id: str
    doc_id: str
    text: str
    section: str | None = None
    page: int | None = Field(default=None, ge=0)
    metadata: DocumentMetadata


class IngestedDocument(BaseModel):
    """Result of a successful ingestion."""

    doc_id: str
    metadata: DocumentMetadata
    chunk_count: int = Field(ge=0)
