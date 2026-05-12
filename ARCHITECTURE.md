# Architecture

## Goals

1. **On-premise by construction** — no component requires external network egress.
2. **Auditability** — every answer is reproducible from the audit log alone.
3. **Swappable LLM** — any OpenAI-compatible endpoint (LM Studio, Ollama, vLLM) works.
4. **Operability** — single Docker Compose file gets a small business running in minutes.

## Component view

```
┌────────────────────────────────────────────────────────────────────────┐
│                         apps/                                           │
│  ┌──────────────────┐                  ┌──────────────────────────┐    │
│  │ streamlit_app.py │                  │         api.py           │    │
│  │  (employee UI)   │                  │      (FastAPI HRIS)      │    │
│  └────────┬─────────┘                  └────────────┬─────────────┘    │
│           │                                         │                   │
└───────────┼─────────────────────────────────────────┼───────────────────┘
            ▼                                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     src/policypilot/  (library)                         │
│                                                                         │
│  ingestion/        retrieval/         generation/        audit/         │
│  ├─ loader        ├─ vector_store    ├─ llm_client      ├─ logger      │
│  ├─ chunker       ├─ hybrid_retriever├─ prompts         └─ viewer      │
│  └─ metadata      └─ reranker        └─ streaming                       │
│                                                                         │
│  models/  (Pydantic DTOs)    config.py   exceptions.py                  │
└────────────────────────────────────────────────────────────────────────┘
            │                                         │
            ▼                                         ▼
   ┌──────────────────┐                      ┌──────────────────┐
   │  ChromaDB        │                      │  LM Studio       │
   │  (persistent)    │                      │  OpenAI API      │
   └──────────────────┘                      └──────────────────┘
```

## Query sequence

```
User ──question──▶ UI/API
              │
              ▼
       HybridRetriever
        ├─ Dense (BGE) ──▶ ChromaDB
        └─ Sparse (BM25) ──▶ in-memory index
              │
              ▼ fused candidates (top 10)
          Reranker (cross-encoder)
              │
              ▼ top RERANK_TOP_N
          PromptBuilder ──system + numbered context──▶ LLM (LM Studio)
              │
              ▼ streamed tokens
        Citation extractor ──▶ QueryResponse
              │
              ▼
       AuditLogger.log_query  ──append──▶ logs/audit.jsonl
              │
              ▼
            User
```

## Data flow — ingestion

```
File ──▶ Loader (PDF/DOCX/TXT/MD)
        │
        ▼
  MetadataExtractor
   (effective_date, version, doc_type, sha256)
        │
        ▼
   Dedup check ──skip if sha256 already in vector store
        │
        ▼
  Chunker (header-aware, then sentence splitter)
        │
        ▼
  Embedder (BGE-small) ──▶ ChromaDB.add_chunks
```

## Storage layout

```
chroma_db/
└── <collection>/         # one collection per deployment
logs/
├── policypilot.log       # rotating app log
└── audit.jsonl           # append-only, daily-rotated
data/
├── sample_policies/      # seed documents
└── uploads/              # admin-uploaded documents
```

## Security model

| Surface          | Control                                                                  |
| ---------------- | ------------------------------------------------------------------------ |
| FastAPI          | `X-API-Key` header verified against `API_KEY` env var.                   |
| Streamlit admin  | Password gate against `ADMIN_PASSWORD`; admin role stored in session.    |
| LLM endpoint     | Bound to localhost; reached from containers via `host.docker.internal`.  |
| Vector store     | Local filesystem; no network listener.                                   |
| Audit log        | Append-only JSONL; erasure only via explicit user-id deletion.           |
| Secrets          | Loaded via `pydantic-settings` from `.env`; never committed.             |

## Failure modes & responses

| Failure                       | Behaviour                                                          |
| ----------------------------- | ------------------------------------------------------------------ |
| LM Studio unreachable         | API returns 503; UI shows red status badge.                        |
| Empty / low-confidence retrieval | Model refuses with the standard refusal phrase; logged in audit. |
| Corrupt document on ingest    | `IngestionError` raised; document skipped; remaining batch continues. |
| Audit log write fails         | Logged at ERROR; query still answered (degraded compliance mode).  |

## Extension points

- **New LLM provider:** swap `generation/llm_client.py` — interface is `chat(messages, stream)`.
- **New vector store:** implement `retrieval/vector_store.py` interface (`add_chunks`, `query`, `delete_by_doc_id`).
- **New chunking strategy:** add a strategy module under `ingestion/` and register in `chunker.py`.
- **Multi-tenancy (v0.3):** namespace ChromaDB collections per tenant; thread `tenant_id` through `models/query.py`.
