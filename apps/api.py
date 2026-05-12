"""FastAPI programmatic interface for HRIS / ITSM integrations."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from policypilot import __version__
from policypilot.audit.logger import AuditLogger
from policypilot.config import configure_logging, get_settings
from policypilot.exceptions import (
    IngestionError,
    LLMError,
    LLMUnavailableError,
    PolicyPilotError,
    UnsupportedFormatError,
)
from policypilot.generation.llm_client import LLMClient
from policypilot.generation.streaming import QueryPipeline
from policypilot.ingestion.pipeline import ingest_path
from policypilot.models.audit import AuditEntry, Feedback, RetrievedChunkRecord
from policypilot.models.query import QueryRequest, QueryResponse
from policypilot.retrieval.hybrid_retriever import HybridRetriever
from policypilot.retrieval.reranker import Reranker
from policypilot.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class _AppState:
    settings = get_settings()
    vector_store: VectorStore | None = None
    pipeline: QueryPipeline | None = None
    audit: AuditLogger | None = None
    llm: LLMClient | None = None


_state = _AppState()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialise singletons once at process start."""
    configure_logging()
    logger.info("starting PolicyPilot API v%s", __version__)
    _state.vector_store = VectorStore(_state.settings)
    retriever = HybridRetriever(vector_store=_state.vector_store, settings=_state.settings)
    _state.llm = LLMClient(_state.settings)
    _state.pipeline = QueryPipeline(
        retriever=retriever,
        reranker=Reranker(_state.settings),
        llm=_state.llm,
        settings=_state.settings,
    )
    _state.audit = AuditLogger(_state.settings)
    yield
    logger.info("shutting down PolicyPilot API")


app = FastAPI(
    title="PolicyPilot API",
    description="Privacy-first HR & compliance assistant.",
    version=__version__,
    lifespan=lifespan,
)


# --------------------------------------------------------------------- auth


def require_api_key(x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    """Verify the ``X-API-Key`` header against the configured ``API_KEY``."""
    settings = get_settings()
    if not x_api_key or x_api_key != settings.api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid or missing API key")
    return x_api_key


# --------------------------------------------------------------------- schemas


class HealthResponse(BaseModel):
    status: str
    version: str
    lm_studio_reachable: bool
    vector_store_chunks: int


class DocumentRecord(BaseModel):
    doc_id: str
    filename: str
    doc_type: str = ""
    version: str = ""
    effective_date: str = ""
    ingested_at: str = ""
    sha256: str = ""


class FeedbackRequest(BaseModel):
    timestamp: str
    user_id: str
    feedback: Feedback = Field(default=Feedback.NONE)


class AuditPage(BaseModel):
    total: int
    page: int
    page_size: int
    entries: list[dict]


# --------------------------------------------------------------------- routes


@app.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Lightweight health probe — no auth required."""
    assert _state.llm is not None and _state.vector_store is not None
    return HealthResponse(
        status="ok",
        version=__version__,
        lm_studio_reachable=_state.llm.health(),
        vector_store_chunks=_state.vector_store.count(),
    )


@app.post(
    "/api/v1/query",
    response_model=QueryResponse,
    tags=["query"],
    dependencies=[Depends(require_api_key)],
)
def query(req: QueryRequest) -> QueryResponse:
    """Ask a policy question and receive a cited answer."""
    assert _state.pipeline is not None and _state.audit is not None
    try:
        response, chunks = _state.pipeline.answer(req.question, req.history)
    except LLMUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    _state.audit.log(
        AuditEntry(
            user_id=req.user_id,
            question=req.question,
            answer=response.answer,
            refused=response.refused,
            model=response.model,
            response_time_ms=response.response_time_ms,
            retrieved_chunks=[
                RetrievedChunkRecord(
                    chunk_id=c.chunk_id,
                    source=str(c.metadata.get("filename", "unknown")),
                    score=float(c.score),
                    snippet=c.text[:300],
                )
                for c in chunks
            ],
        )
    )
    return response


@app.post(
    "/api/v1/feedback",
    tags=["query"],
    dependencies=[Depends(require_api_key)],
)
def submit_feedback(req: FeedbackRequest) -> dict[str, bool]:
    """Attach a thumbs-up/down to a previously-logged query."""
    assert _state.audit is not None
    found = _state.audit.update_feedback(req.timestamp, req.user_id, req.feedback.value)
    return {"updated": found}


@app.get(
    "/api/v1/documents",
    response_model=list[DocumentRecord],
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
)
def list_documents() -> list[DocumentRecord]:
    """List every ingested document."""
    assert _state.vector_store is not None
    return [DocumentRecord(**d) for d in _state.vector_store.all_documents()]


@app.post(
    "/api/v1/documents",
    response_model=DocumentRecord,
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
)
async def upload_document(file: UploadFile = File(...)) -> DocumentRecord:
    """Upload and ingest a single policy document."""
    assert _state.vector_store is not None
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="filename is required")

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = ingest_path(tmp_path, _state.vector_store)
    except UnsupportedFormatError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except IngestionError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    if result is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail="document with this content is already ingested"
        )
    return DocumentRecord(
        doc_id=result.doc_id,
        filename=file.filename,
        doc_type=result.metadata.doc_type.value,
        version=result.metadata.version or "",
        effective_date=result.metadata.effective_date.isoformat()
        if result.metadata.effective_date
        else "",
        ingested_at=result.metadata.ingested_at.isoformat(),
        sha256=result.metadata.sha256,
    )


@app.delete(
    "/api/v1/documents/{doc_id}",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
)
def delete_document(doc_id: str) -> dict[str, int]:
    """Remove a document and its embeddings from the vector store."""
    assert _state.vector_store is not None
    removed = _state.vector_store.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="document not found")
    return {"chunks_removed": removed}


@app.get(
    "/api/v1/audit",
    response_model=AuditPage,
    tags=["audit"],
    dependencies=[Depends(require_api_key)],
)
def audit_log(
    from_date: date | None = Query(default=None, alias="from"),
    to_date: date | None = Query(default=None, alias="to"),
    user_id: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> AuditPage:
    """Paginated audit-log retrieval."""
    assert _state.audit is not None
    entries = _state.audit.iter_entries(from_date, to_date, user_id)
    start = (page - 1) * page_size
    return AuditPage(
        total=len(entries),
        page=page,
        page_size=page_size,
        entries=entries[start : start + page_size],
    )


@app.delete(
    "/api/v1/audit/users/{user_id}",
    tags=["audit"],
    dependencies=[Depends(require_api_key)],
)
def erase_user_logs(user_id: str) -> dict[str, int]:
    """GDPR / DPDP right-to-erasure for a specific user id."""
    assert _state.audit is not None
    return {"entries_removed": _state.audit.delete_user_logs(user_id)}


@app.exception_handler(PolicyPilotError)
async def _policypilot_exception_handler(_, exc: PolicyPilotError) -> JSONResponse:
    return JSONResponse(
        status_code=500, content={"error": exc.__class__.__name__, "detail": str(exc)}
    )
