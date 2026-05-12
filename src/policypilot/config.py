"""Application configuration loaded from environment variables.

Uses Pydantic Settings to provide a single, typed, cached source of truth.
"""

from __future__ import annotations

import logging
import logging.handlers
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Values are read from process environment, then from a ``.env`` file
    in the working directory, then from class defaults.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LM Studio ---
    lm_studio_base_url: str = Field(default="http://localhost:1234/v1")
    lm_studio_api_key: str = Field(default="lm-studio")
    lm_studio_model: str = Field(default="local-model")
    lm_studio_timeout: int = Field(default=120, ge=1)

    # --- Embeddings & reranker ---
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_device: str = Field(default="cpu")
    reranker_model: str = Field(default="BAAI/bge-reranker-base")

    # --- RAG ---
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=50, ge=0, le=512)
    top_k: int = Field(default=4, ge=1, le=50)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rerank_top_n: int = Field(default=2, ge=1, le=20)

    # --- Storage ---
    chroma_persist_dir: Path = Field(default=Path("./chroma_db"))
    chroma_collection: str = Field(default="policypilot")
    audit_log_path: Path = Field(default=Path("./logs/audit.jsonl"))

    # --- API ---
    api_key: str = Field(default="change_me_in_production")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)

    # --- Streamlit admin ---
    admin_password: str = Field(default="change_me_admin")

    # --- Logging ---
    log_level: str = Field(default="INFO")
    log_file: Path = Field(default=Path("./logs/policypilot.log"))

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid log level: {v}")
        return v

    def ensure_directories(self) -> None:
        """Create required on-disk directories if they do not exist."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide ``Settings`` instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings


_LOG_CONFIGURED = False


def configure_logging(settings: Settings | None = None) -> None:
    """Configure root logger with a rotating file handler and console output.

    Idempotent — safe to call multiple times.
    """
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return
    settings = settings or get_settings()
    settings.ensure_directories()

    root = logging.getLogger()
    root.setLevel(settings.log_level)

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = logging.handlers.RotatingFileHandler(
        settings.log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(settings.log_level)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(settings.log_level)

    # Replace any pre-existing handlers to keep config deterministic.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)

    _LOG_CONFIGURED = True
