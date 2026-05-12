"""Shared pytest fixtures.

Heavy-weight third-party services (LM Studio, the embedding model, the
cross-encoder) are stubbed so the suite runs in seconds with no network or GPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Force every test to use a fresh chroma dir, audit log, and log file."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "logs" / "audit.jsonl"))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "logs" / "app.log"))
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-admin")
    monkeypatch.setenv("LM_STUDIO_MODEL", "test-model")
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")

    # Reset the cached settings/logging singletons.
    from policypilot import config as cfg

    cfg.get_settings.cache_clear()
    cfg._LOG_CONFIGURED = False
    # Clear fine-tune config cache too — ``finetune`` package only imported
    # if installed, so guard the import.
    try:
        from policypilot.finetune.config import get_finetune_config

        get_finetune_config.cache_clear()
    except ImportError:
        pass
    yield tmp_path
    cfg.get_settings.cache_clear()


class _FakeEmbedder:
    """Deterministic 16-dim hashing embedder — no torch required."""

    def encode(
        self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False
    ) -> Any:
        import math

        out: list[list[float]] = []
        for t in texts:
            vec = [0.0] * 16
            for tok in t.lower().split():
                vec[hash(tok) % 16] += 1.0
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vec = [v / norm for v in vec]
            out.append(vec)

        class _Arr(list):  # mimic numpy ``.tolist()``
            def tolist(self) -> list[list[float]]:
                return list(self)

        return _Arr(out)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> _FakeEmbedder:
    """Replace the sentence-transformer embedder with a deterministic stub."""
    from policypilot.retrieval import vector_store as vs_mod

    fake = _FakeEmbedder()
    monkeypatch.setattr(vs_mod, "_EMBEDDER", fake, raising=False)
    monkeypatch.setattr(vs_mod, "_get_embedder", lambda _settings: fake)
    return fake


class _FakeReranker:
    def rerank(self, query: str, candidates: list[Any], top_n: int | None = None) -> list[Any]:
        return candidates[: top_n or len(candidates)]


@pytest.fixture
def fake_reranker() -> _FakeReranker:
    return _FakeReranker()


class _FakeLLM:
    """Echoing fake LLM that always cites [Source 1] when context is present."""

    def __init__(self, *, refuse: bool = False) -> None:
        self.refuse = refuse
        self.last_messages: list[dict[str, str]] = []

    def health(self) -> bool:
        return True

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        self.last_messages = messages
        user = messages[-1]["content"]
        if self.refuse or "(no relevant policy excerpts" in user:
            from policypilot.generation.prompts import REFUSAL_PHRASE

            return REFUSAL_PHRASE
        return "Per policy, employees are entitled to 20 days of annual leave [Source 1]."

    def chat_stream(self, messages: list[dict[str, str]], temperature: float = 0.1):
        for tok in self.chat(messages).split():
            yield tok + " "


@pytest.fixture
def fake_llm() -> _FakeLLM:
    return _FakeLLM()


@pytest.fixture
def sample_handbook_text() -> str:
    return (
        "# Acme Employee Handbook\n\n"
        "Effective: 2026-01-01\nVersion: 1.0\nDepartment: People Operations\n\n"
        "## 1. Annual Leave\n"
        "Every full-time employee is entitled to 20 days of annual leave per calendar year. "
        "Up to 5 days may be carried forward; the remainder lapses on December 31.\n\n"
        "## 2. Sick Leave\n"
        "Employees receive 12 days of paid sick leave per calendar year, separate from annual leave.\n\n"
        "## 3. Maternity Leave\n"
        "Birthing parents are entitled to 26 weeks of paid maternity leave.\n"
    )
