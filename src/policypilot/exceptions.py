"""Custom exception hierarchy for PolicyPilot.

A flat hierarchy keeps callers' ``except`` blocks narrow and intention-revealing.
"""

from __future__ import annotations


class PolicyPilotError(Exception):
    """Root exception for all PolicyPilot-raised errors."""


class ConfigError(PolicyPilotError):
    """Raised when configuration is missing or invalid."""


class IngestionError(PolicyPilotError):
    """Raised when document loading, parsing, or embedding fails."""


class UnsupportedFormatError(IngestionError):
    """Raised when an unsupported document format is encountered."""


class RetrievalError(PolicyPilotError):
    """Raised when the retrieval pipeline fails."""


class VectorStoreError(RetrievalError):
    """Raised on vector-store I/O or query errors."""


class LLMError(PolicyPilotError):
    """Raised when the LLM client fails or returns an unusable response."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM endpoint is unreachable."""


class AuditError(PolicyPilotError):
    """Raised when the audit log cannot be written or read."""


class AuthError(PolicyPilotError):
    """Raised when API or admin authentication fails."""
