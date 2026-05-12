# Architecture Diagram

```
                                      ┌─────────────────────┐
                                      │     Web browser     │
                                      └──────────┬──────────┘
                                                 │  HTTPS
                                                 ▼
                                      ┌─────────────────────┐
                                      │  Caddy / Nginx       │
                                      │  Reverse proxy + TLS │
                                      └──────────┬──────────┘
                            ┌────────────────────┴────────────────────┐
                            │                                         │
                            ▼                                         ▼
              ┌──────────────────────────┐              ┌──────────────────────────┐
              │   Streamlit UI :8501     │              │     FastAPI API :8000    │
              │   (employee chat)        │              │     (HRIS integration)   │
              └────────────┬─────────────┘              └────────────┬─────────────┘
                           └──────────────┬───────────────────────────┘
                                          ▼
                          ┌──────────────────────────────┐
                          │    QueryPipeline (orchestrator)
                          │                              │
                          │  ┌─────────┐   ┌──────────┐  │
                          │  │ Hybrid  │──▶│ Reranker │  │
                          │  │Retriever│   │ (cross-  │  │
                          │  │         │   │ encoder) │  │
                          │  └────┬────┘   └────┬─────┘  │
                          │       │             │        │
                          │       ▼             ▼        │
                          │  ┌─────────┐   ┌──────────┐  │
                          │  │  Prompt │──▶│   LLM    │──┼───▶ LM Studio :1234
                          │  │ builder │   │  client  │  │
                          │  └─────────┘   └──────────┘  │
                          └────────┬────────────┬────────┘
                                   │            │
                                   ▼            ▼
                       ┌──────────────────┐  ┌──────────────────┐
                       │     ChromaDB     │  │ JSONL audit log  │
                       │   /data/chroma_db│  │ /data/logs       │
                       └──────────────────┘  └──────────────────┘

      Ingestion path (admin-only):
      File ──▶ Loader (PDF/DOCX/TXT/MD)
            ──▶ MetadataExtractor (effective_date, version, sha256)
            ──▶ Dedup check
            ──▶ Chunker (header-aware)
            ──▶ Embedder (BGE-small) ──▶ ChromaDB
```

## Trust boundary

Everything inside the dashed box below stays on Acme infrastructure:

```
┌──────────────────────────────────────────────────────────────┐
│                  Acme private network / VPC                  │
│                                                              │
│  Browser ── Reverse proxy ── PolicyPilot ── ChromaDB         │
│                                  │                           │
│                                  └── LM Studio (local LLM)   │
└──────────────────────────────────────────────────────────────┘
```

No request leaves this boundary. The LLM is local; the embedder is local; the vector store is local; the audit log is local.
