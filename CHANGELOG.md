# Changelog

All notable changes to PolicyPilot are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — Unreleased

### Added
- LoRA fine-tuning module for tone, format, and refusal behavior.
- GGUF export pipeline for LM Studio deployment (merge → f16 → Q4_K_M).
- Side-by-side base vs tuned model evaluation framework with Plotly HTML report.
- 60 hand-crafted training examples for Acme Corp HR scenarios (30 tone, 15 refusal, 15 format).
- Complete fine-tuning CLI via `scripts/finetune.py` with `download-base`, `build-dataset`, `train`, `export-gguf`, `install-lm-studio`, `evaluate`, and `all` subcommands.
- New `[finetune]` optional-dependencies group (transformers, peft, trl, accelerate).
- `docs/finetuning_guide.md` covering when to fine-tune, hardware, walkthrough, and troubleshooting.

## [0.1.0] — 2026-05-11

### Added
- Initial public release.
- Multi-format document ingestion (PDF, DOCX, TXT, Markdown) with SHA-256 deduplication.
- Section-aware chunking that respects markdown headers and never splits mid-policy.
- Hybrid retrieval combining dense BGE embeddings, BM25 sparse search, and cross-encoder re-ranking.
- LM Studio OpenAI-compatible client with streaming, retries, and conversation memory.
- Refusal-enforcing system prompt — the model cites or declines to answer.
- Streamlit employee chat UI with citations, confidence scores, thumbs feedback, PDF export, and a password-gated admin role.
- FastAPI programmatic API with `X-API-Key` authentication and full OpenAPI documentation.
- Append-only JSONL audit log with daily rotation and DPDP/GDPR right-to-erasure support.
- CLI audit log viewer (`policypilot-audit`).
- 30-case hand-crafted HR evaluation dataset across seven categories.
- Optional RAGAS-based evaluation suite with Plotly HTML reports.
- Three realistic Acme Corp sample policies for instant demoability.
- Docker + docker-compose deployment artifacts.
- GitHub Actions CI for tests, lint, and evaluation.
