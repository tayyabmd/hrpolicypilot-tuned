"""CLI for querying and erasing audit logs.

Examples
--------
    policypilot-audit --from 2026-05-01 --to 2026-05-11
    policypilot-audit --user alice@acme.com --export csv > out.csv
    policypilot-audit --delete-user alice@acme.com
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from datetime import date

from policypilot.audit.logger import AuditLogger


def _parse_date(s: str) -> date:
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from exc


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="policypilot-audit",
        description="Query and manage the PolicyPilot audit log.",
    )
    p.add_argument("--from", dest="from_date", type=_parse_date, help="Start date (inclusive)")
    p.add_argument("--to", dest="to_date", type=_parse_date, help="End date (inclusive)")
    p.add_argument("--user", dest="user_id", help="Filter by user id")
    p.add_argument(
        "--export",
        choices=("json", "csv"),
        default="json",
        help="Output format (default: json)",
    )
    p.add_argument(
        "--delete-user",
        dest="delete_user",
        help="GDPR/DPDP erasure: remove every entry for this user id",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``policypilot-audit`` console script."""
    args = _build_parser().parse_args(argv)
    logger = AuditLogger()

    if args.delete_user:
        removed = logger.delete_user_logs(args.delete_user)
        print(f"Erased {removed} audit entries for {args.delete_user}", file=sys.stderr)
        return 0

    entries = logger.iter_entries(args.from_date, args.to_date, args.user_id)

    if args.export == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(
            [
                "timestamp",
                "user_id",
                "question",
                "answer",
                "model",
                "refused",
                "response_time_ms",
                "feedback",
            ]
        )
        for e in entries:
            writer.writerow(
                [
                    e.get("timestamp", ""),
                    e.get("user_id", ""),
                    e.get("question", ""),
                    e.get("answer", ""),
                    e.get("model", ""),
                    e.get("refused", ""),
                    e.get("response_time_ms", ""),
                    e.get("feedback", ""),
                ]
            )
    else:
        for e in entries:
            print(json.dumps(e, ensure_ascii=False))
    print(f"\n{len(entries)} entries", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
