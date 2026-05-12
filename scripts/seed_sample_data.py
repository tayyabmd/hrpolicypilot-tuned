"""Seed PolicyPilot's vector store with the bundled Acme sample policies."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from policypilot.config import configure_logging, get_settings
from policypilot.exceptions import IngestionError
from policypilot.ingestion.pipeline import ingest_path
from policypilot.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_policies"


def main(argv: list[str] | None = None) -> int:
    """Ingest every supported document under ``data/sample_policies/``."""
    configure_logging()
    settings = get_settings()
    src_dir = Path(argv[0]) if argv else DEFAULT_DIR

    if not src_dir.exists():
        print(f"source directory not found: {src_dir}", file=sys.stderr)
        return 2

    vs = VectorStore(settings)
    files = sorted(p for p in src_dir.iterdir() if p.is_file())
    if not files:
        print(f"no documents found in {src_dir}", file=sys.stderr)
        return 1

    seeded = skipped = failed = 0
    for path in files:
        try:
            result = ingest_path(path, vs)
        except IngestionError as exc:
            logger.error("failed to ingest %s: %s", path.name, exc)
            failed += 1
            continue
        if result is None:
            print(f"  skipped (already ingested): {path.name}")
            skipped += 1
        else:
            print(f"  ingested {path.name} -> {result.chunk_count} chunks")
            seeded += 1

    print(
        f"\nDone: {seeded} ingested, {skipped} skipped, {failed} failed. "
        f"Total chunks in store: {vs.count()}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
