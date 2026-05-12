"""Heuristic metadata extraction from document text and filename."""

from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path

from policypilot.models.document import DocumentMetadata, DocumentType

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"version[:\s]+v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)
_EFFECTIVE_RE = re.compile(r"effective(?:\s+date)?[:\s]+(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_DEPT_RE = re.compile(r"department[:\s]+([A-Za-z &\-]+)", re.IGNORECASE)

_TYPE_HINTS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.HANDBOOK: ("handbook",),
    DocumentType.CODE_OF_CONDUCT: ("code_of_conduct", "code-of-conduct", "conduct"),
    DocumentType.SOP: ("sop", "standard_operating", "standard-operating"),
    DocumentType.POLICY: ("policy", "policies"),
}


def _infer_doc_type(filename: str, text: str) -> DocumentType:
    name = filename.lower()
    head = text[:500].lower()
    for doc_type, hints in _TYPE_HINTS.items():
        if any(h in name or h in head for h in hints):
            return doc_type
    return DocumentType.OTHER


def extract_metadata(
    path: Path, text: str, sha256: str, page_count: int | None
) -> DocumentMetadata:
    """Build a ``DocumentMetadata`` from a parsed document.

    Args:
        path: Source file path (used for filename).
        text: Parsed document text — the first ~2 KB are scanned for metadata.
        sha256: Hex SHA-256 digest of the source file.
        page_count: Number of pages if known (PDF), else ``None``.

    Returns:
        Populated ``DocumentMetadata`` instance.
    """
    head = text[:2048]

    version_match = _VERSION_RE.search(head)
    effective_match = _EFFECTIVE_RE.search(head)
    dept_match = _DEPT_RE.search(head)

    effective_date: date | None = None
    if effective_match:
        try:
            effective_date = date.fromisoformat(effective_match.group(1))
        except ValueError:
            logger.warning("invalid effective date in %s", path.name)

    return DocumentMetadata(
        filename=path.name,
        sha256=sha256,
        doc_type=_infer_doc_type(path.name, text),
        version=version_match.group(1) if version_match else None,
        effective_date=effective_date,
        department=dept_match.group(1).strip() if dept_match else None,
        page_count=page_count,
    )
