"""Merge tone, refusal, and format JSONL templates into a single training file.

Validates that every record matches the expected chat-template schema before
it is written to the output. The output JSONL is consumed directly by the
``trl.SFTTrainer`` via ``datasets.load_dataset("json", ...)``.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from policypilot.finetune.config import FineTuneConfig, get_finetune_config

logger = logging.getLogger(__name__)

VALID_ROLES = {"system", "user", "assistant"}
EXPECTED_TURN_COUNT = 3  # system, user, assistant
TEMPLATE_FILES = (
    "tone_examples.jsonl",
    "refusal_examples.jsonl",
    "format_examples.jsonl",
)


@dataclass(slots=True)
class DatasetStats:
    """Summary statistics for a built training dataset."""

    total_examples: int
    by_template: dict[str, int]
    avg_user_chars: float
    avg_assistant_chars: float
    max_assistant_chars: int

    def render(self) -> str:
        """Pretty multi-line summary for the CLI."""
        lines = [
            f"  Total examples         : {self.total_examples}",
            "  Per-template breakdown :",
        ]
        for name, count in self.by_template.items():
            lines.append(f"    - {name:<25} {count}")
        lines.extend(
            [
                f"  Avg user-msg chars     : {self.avg_user_chars:.1f}",
                f"  Avg assistant chars    : {self.avg_assistant_chars:.1f}",
                f"  Max assistant chars    : {self.max_assistant_chars}",
            ]
        )
        return "\n".join(lines)


def validate_record(record: dict) -> None:
    """Raise ``ValueError`` if ``record`` is not a valid chat-template example."""
    if "messages" not in record or not isinstance(record["messages"], list):
        raise ValueError("record missing 'messages' list")
    msgs = record["messages"]
    if len(msgs) != EXPECTED_TURN_COUNT:
        raise ValueError(f"expected {EXPECTED_TURN_COUNT} turns, got {len(msgs)}")
    expected_order = ("system", "user", "assistant")
    for i, (msg, expected_role) in enumerate(zip(msgs, expected_order, strict=True)):
        if not isinstance(msg, dict):
            raise ValueError(f"turn {i} is not an object")
        if msg.get("role") != expected_role:
            raise ValueError(f"turn {i} role={msg.get('role')!r}, expected {expected_role!r}")
        if msg.get("role") not in VALID_ROLES:
            raise ValueError(f"turn {i} has invalid role {msg.get('role')!r}")
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"turn {i} has empty/non-string content")


def load_template(path: Path) -> list[dict]:
    """Load and validate every record in a template JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"template not found: {path}")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{lineno} invalid JSON: {exc}") from exc
            try:
                validate_record(rec)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{lineno} {exc}") from exc
            records.append(rec)
    return records


def build_dataset(
    cfg: FineTuneConfig | None = None,
    *,
    shuffle: bool = True,
    seed: int = 42,
) -> DatasetStats:
    """Merge all template JSONL files into a single training dataset.

    The output file is written to ``cfg.training_data``. Returns summary stats.
    """
    cfg = cfg or get_finetune_config()
    cfg.ensure_directories()

    by_template: dict[str, int] = {}
    all_records: list[dict] = []

    for name in TEMPLATE_FILES:
        path = cfg.templates_dir / name
        records = load_template(path)
        by_template[name] = len(records)
        all_records.extend(records)
        logger.info("loaded %d examples from %s", len(records), name)

    if shuffle:
        random.Random(seed).shuffle(all_records)

    user_lens = [r["messages"][1]["content"].__len__() for r in all_records]
    asst_lens = [r["messages"][2]["content"].__len__() for r in all_records]

    cfg.training_data.parent.mkdir(parents=True, exist_ok=True)
    with cfg.training_data.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = DatasetStats(
        total_examples=len(all_records),
        by_template=by_template,
        avg_user_chars=sum(user_lens) / len(user_lens) if user_lens else 0.0,
        avg_assistant_chars=sum(asst_lens) / len(asst_lens) if asst_lens else 0.0,
        max_assistant_chars=max(asst_lens) if asst_lens else 0,
    )
    logger.info(
        "wrote %d training examples -> %s",
        stats.total_examples,
        cfg.training_data,
    )
    return stats
