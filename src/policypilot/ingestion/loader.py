"""Multi-format document loaders.

Supports PDF, DOCX, TXT, and Markdown. Returns raw text plus per-page text
where the underlying format provides pages.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from policypilot.exceptions import IngestionError, UnsupportedFormatError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass
class LoadedDocument:
    """In-memory representation of a parsed source document."""

    path: Path
    text: str
    pages: list[str] = field(default_factory=list)
    sha256: str = ""

    @property
    def page_count(self) -> int | None:
        return len(self.pages) if self.pages else None


def compute_sha256(path: Path) -> str:
    """Stream-hash a file and return its hex SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_pdf(path: Path) -> tuple[str, list[str]]:
    try:
        import fitz  # type: ignore[import-not-found]  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dep present in requirements
        raise IngestionError("PyMuPDF (pymupdf) is required to read PDF files") from exc

    pages: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    return "\n\n".join(pages), pages


def _load_docx(path: Path) -> tuple[str, list[str]]:
    try:
        from docx import Document  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise IngestionError("python-docx is required to read DOCX files") from exc
    document = Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs), []


def _load_text(path: Path) -> tuple[str, list[str]]:
    return path.read_text(encoding="utf-8", errors="replace"), []


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
}


def load_document(path: str | Path) -> LoadedDocument:
    """Load and parse a single document from disk.

    Args:
        path: Path to the source file.

    Returns:
        LoadedDocument populated with text, pages (when applicable), and SHA-256.

    Raises:
        IngestionError: If the file is missing or cannot be parsed.
        UnsupportedFormatError: If the extension is not supported.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise IngestionError(f"document not found: {p}")
    ext = p.suffix.lower()
    if ext not in _LOADERS:
        raise UnsupportedFormatError(
            f"unsupported format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    logger.info("loading document path=%s ext=%s", p, ext)
    try:
        text, pages = _LOADERS[ext](p)
    except (IngestionError, UnsupportedFormatError):
        raise
    except Exception as exc:
        raise IngestionError(f"failed to parse {p.name}: {exc}") from exc

    return LoadedDocument(path=p, text=text, pages=pages, sha256=compute_sha256(p))
