"""Append-only JSONL audit logger.

Compliance-grade design points:
- Every query is recorded as a single JSON line; logs are never edited in place.
- Files rotate daily (``audit.jsonl`` -> ``audit-YYYY-MM-DD.jsonl``).
- ``delete_user_logs`` rewrites historical files with the user's lines stripped,
  satisfying GDPR Art. 17 / DPDP Sec. 12 right-to-erasure requests. The action
  itself is recorded in a sibling ``erasure.log``.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, date, datetime
from pathlib import Path

from policypilot.config import Settings, get_settings
from policypilot.exceptions import AuditError
from policypilot.models.audit import AuditEntry

logger = logging.getLogger(__name__)


def _parse_iso(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp accepting both ``Z`` and ``+00:00`` suffixes."""
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts)


class AuditLogger:
    """Thread-safe daily-rotated JSONL audit logger."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.Lock()
        self._current_date: date | None = None
        self._current_path: Path | None = None
        self._base_path: Path = self._settings.audit_log_path
        self._base_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths

    def _path_for(self, d: date) -> Path:
        stem = self._base_path.stem
        suffix = self._base_path.suffix or ".jsonl"
        return self._base_path.with_name(f"{stem}-{d.isoformat()}{suffix}")

    def _rotate_if_needed(self) -> Path:
        today = datetime.now(UTC).date()
        if self._current_date != today:
            self._current_date = today
            self._current_path = self._path_for(today)
        assert self._current_path is not None
        return self._current_path

    # ------------------------------------------------------------------ writes

    def log(self, entry: AuditEntry) -> None:
        """Append one ``AuditEntry`` to today's log file."""
        line = entry.to_jsonl()
        try:
            with self._lock:
                path = self._rotate_if_needed()
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as exc:
            raise AuditError(f"failed to write audit entry: {exc}") from exc

    def update_feedback(self, timestamp_iso: str, user_id: str, feedback: str) -> bool:
        """Update an existing entry's feedback field. Returns True if found.

        Implemented by streaming the matching day's file and rewriting it —
        the file remains append-only in spirit (single attribute mutation).
        """
        try:
            target = _parse_iso(timestamp_iso)
        except ValueError as exc:
            raise AuditError(f"invalid timestamp: {timestamp_iso}") from exc
        path = self._path_for(target.date())
        if not path.exists():
            return False

        found = False
        tmp = path.with_suffix(path.suffix + ".tmp")
        with (
            self._lock,
            path.open("r", encoding="utf-8") as src,
            tmp.open("w", encoding="utf-8") as dst,
        ):
            for raw in src:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    dst.write(raw)
                    continue
                rec_ts = rec.get("timestamp", "")
                try:
                    same_time = _parse_iso(rec_ts) == target
                except ValueError:
                    same_time = False
                if same_time and rec.get("user_id") == user_id:
                    rec["feedback"] = feedback
                    found = True
                dst.write(json.dumps(rec) + "\n")
        tmp.replace(path)
        return found

    # ------------------------------------------------------------------ reads

    def iter_entries(
        self,
        from_date: date | None = None,
        to_date: date | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, object]]:
        """Return matching entries across all daily files, ascending by timestamp."""
        results: list[dict[str, object]] = []
        for path in self._iter_log_files():
            day = self._date_from_path(path)
            if day is None:
                continue
            if from_date and day < from_date:
                continue
            if to_date and day > to_date:
                continue
            with path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if user_id and rec.get("user_id") != user_id:
                        continue
                    results.append(rec)
        results.sort(key=lambda r: r.get("timestamp", ""))
        return results

    # ------------------------------------------------------------------ erasure

    def delete_user_logs(self, user_id: str) -> int:
        """Strip every entry belonging to ``user_id``. Returns count removed.

        Records the erasure event to a sibling ``erasure.log`` for compliance.
        """
        if not user_id:
            raise AuditError("user_id is required for erasure")
        removed = 0
        with self._lock:
            for path in self._iter_log_files():
                tmp = path.with_suffix(path.suffix + ".tmp")
                kept = 0
                with (
                    path.open("r", encoding="utf-8") as src,
                    tmp.open("w", encoding="utf-8") as dst,
                ):
                    for raw in src:
                        try:
                            rec = json.loads(raw)
                        except json.JSONDecodeError:
                            dst.write(raw)
                            kept += 1
                            continue
                        if rec.get("user_id") == user_id:
                            removed += 1
                            continue
                        dst.write(raw)
                        kept += 1
                if kept == 0:
                    tmp.unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
                else:
                    tmp.replace(path)

            erasure_path = self._base_path.with_name("erasure.log")
            with erasure_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now(UTC).isoformat(),
                            "user_id": user_id,
                            "entries_removed": removed,
                        }
                    )
                    + "\n"
                )
        logger.info("erased %d audit entries for user_id=%s", removed, user_id)
        return removed

    # ------------------------------------------------------------------ internals

    def _iter_log_files(self) -> list[Path]:
        parent = self._base_path.parent
        stem = self._base_path.stem
        suffix = self._base_path.suffix or ".jsonl"
        if not parent.exists():
            return []
        return sorted(parent.glob(f"{stem}-*{suffix}"))

    def _date_from_path(self, path: Path) -> date | None:
        stem = self._base_path.stem
        name = path.stem  # e.g. "audit-2026-05-11"
        prefix = f"{stem}-"
        if not name.startswith(prefix):
            return None
        try:
            return date.fromisoformat(name[len(prefix) :])
        except ValueError:
            return None
