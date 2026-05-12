"""Query / response Pydantic models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    """A grounded reference back to a chunk of a source document."""

    model_config = ConfigDict(frozen=True)

    source: str
    section: str | None = None
    page: int | None = Field(default=None, ge=0)
    snippet: str
    score: float = Field(ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    """Request to ask PolicyPilot a policy question."""

    question: str = Field(min_length=3, max_length=2000)
    user_id: str = Field(default="anonymous", max_length=255)
    history: list[dict[str, str]] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Answer + grounding returned to the caller."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    refused: bool = False
    model: str
    response_time_ms: int = Field(ge=0)
