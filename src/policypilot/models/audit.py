"""Audit-log Pydantic models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Feedback(str, Enum):
    """User feedback on an answer."""

    UP = "up"
    DOWN = "down"
    NONE = "none"


class RetrievedChunkRecord(BaseModel):
    """Snapshot of a chunk that influenced an answer (for audit)."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source: str
    score: float
    snippet: str


class AuditEntry(BaseModel):
    """One audited interaction. Serialised to a JSONL line."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_id: str
    question: str
    answer: str
    refused: bool = False
    model: str
    retrieved_chunks: list[RetrievedChunkRecord] = Field(default_factory=list)
    response_time_ms: int = Field(ge=0)
    feedback: Feedback = Feedback.NONE

    def to_jsonl(self) -> str:
        """Serialise as a single JSON line (newline-terminated)."""
        return self.model_dump_json() + "\n"
