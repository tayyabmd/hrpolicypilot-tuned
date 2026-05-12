from __future__ import annotations

import json
import threading
from datetime import UTC, date, datetime

from policypilot.audit.logger import AuditLogger
from policypilot.models.audit import AuditEntry, Feedback


def _entry(user: str = "u1", q: str = "q?") -> AuditEntry:
    return AuditEntry(
        user_id=user,
        question=q,
        answer="a",
        model="m",
        response_time_ms=10,
        feedback=Feedback.NONE,
    )


def test_log_and_iter() -> None:
    logger = AuditLogger()
    logger.log(_entry("alice", "How many sick days?"))
    logger.log(_entry("bob", "Remote work?"))

    entries = logger.iter_entries(user_id="alice")
    assert len(entries) == 1
    assert entries[0]["user_id"] == "alice"


def test_concurrent_writes_do_not_corrupt() -> None:
    logger = AuditLogger()
    threads = [threading.Thread(target=logger.log, args=(_entry(f"u{i}"),)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    entries = logger.iter_entries()
    assert len(entries) == 20
    # Every line must be valid JSON
    path = next(iter(logger._iter_log_files()))
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line)


def test_delete_user_logs_strips_only_target_user() -> None:
    logger = AuditLogger()
    logger.log(_entry("alice"))
    logger.log(_entry("alice"))
    logger.log(_entry("bob"))

    removed = logger.delete_user_logs("alice")
    assert removed == 2
    remaining = logger.iter_entries()
    assert len(remaining) == 1
    assert remaining[0]["user_id"] == "bob"


def test_update_feedback_finds_entry() -> None:
    logger = AuditLogger()
    e = _entry("alice")
    logger.log(e)
    ok = logger.update_feedback(e.timestamp.isoformat(), "alice", "up")
    assert ok
    entries = logger.iter_entries(user_id="alice")
    assert entries[0]["feedback"] == "up"


def test_iter_entries_date_filter() -> None:
    logger = AuditLogger()
    logger.log(_entry("alice"))
    today = datetime.now(UTC).date()
    assert len(logger.iter_entries(from_date=today, to_date=today)) == 1
    far_future = date(2099, 1, 1)
    assert logger.iter_entries(from_date=far_future) == []
