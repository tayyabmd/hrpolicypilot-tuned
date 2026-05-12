"""Unit tests for the fine-tuning module.

Heavy ML deps (transformers/peft/trl) are imported lazily inside trainer.py,
so most tests run with no extra dependencies. The actual one-step training
test is marked ``slow`` and skipped in default CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policypilot.finetune.config import FineTuneConfig, get_finetune_config
from policypilot.finetune.dataset_builder import (
    TEMPLATE_FILES,
    build_dataset,
    load_template,
    validate_record,
)


@pytest.fixture
def finetune_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FineTuneConfig:
    """Provide a config that writes its training file under ``tmp_path``."""
    monkeypatch.setenv("FINETUNE_OUTPUT_DIR", str(tmp_path / "tuned"))
    monkeypatch.setenv("FINETUNE_TRAINING_DATA", str(tmp_path / "train.jsonl"))
    get_finetune_config.cache_clear()
    cfg = get_finetune_config()
    yield cfg
    get_finetune_config.cache_clear()


def test_finetune_config_loads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Env vars with the FINETUNE_ prefix override defaults."""
    monkeypatch.setenv("FINETUNE_LORA_R", "8")
    monkeypatch.setenv("FINETUNE_EPOCHS", "5")
    monkeypatch.setenv("FINETUNE_DEVICE", "cpu")
    get_finetune_config.cache_clear()
    cfg = get_finetune_config()
    assert cfg.lora_r == 8
    assert cfg.epochs == 5
    assert cfg.device == "cpu"
    # Computed paths derive from output_dir.
    assert cfg.adapter_dir == cfg.output_dir / "adapter"
    assert cfg.merged_dir == cfg.output_dir / "merged"
    assert cfg.gguf_path.suffix == ".gguf"
    get_finetune_config.cache_clear()


def test_template_jsonl_files_are_valid() -> None:
    """All bundled JSONL templates must load and validate."""
    cfg = FineTuneConfig()
    counts = {}
    for name in TEMPLATE_FILES:
        records = load_template(cfg.templates_dir / name)
        counts[name] = len(records)
        assert len(records) > 0, f"{name} is empty"
    assert counts["tone_examples.jsonl"] == 30
    assert counts["refusal_examples.jsonl"] == 15
    assert counts["format_examples.jsonl"] == 15


def test_training_data_format_validates_against_chat_template() -> None:
    """``validate_record`` must accept good shapes and reject bad ones."""
    good = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    }
    validate_record(good)  # no raise

    with pytest.raises(ValueError, match="missing 'messages'"):
        validate_record({})

    with pytest.raises(ValueError, match="expected 3 turns"):
        validate_record({"messages": [{"role": "user", "content": "x"}]})

    bad_role = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": "u"},
            {"role": "assistant", "content": "a"},
        ]
    }
    with pytest.raises(ValueError, match="role"):
        validate_record(bad_role)

    empty_content = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "  "},
        ]
    }
    with pytest.raises(ValueError, match="empty"):
        validate_record(empty_content)


def test_dataset_builder_merges_templates_correctly(finetune_cfg: FineTuneConfig) -> None:
    """``build_dataset`` writes a single JSONL with all 60 examples."""
    stats = build_dataset(finetune_cfg, shuffle=False)
    assert stats.total_examples == 60
    assert stats.by_template["tone_examples.jsonl"] == 30
    assert stats.by_template["refusal_examples.jsonl"] == 15
    assert stats.by_template["format_examples.jsonl"] == 15

    lines = finetune_cfg.training_data.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 60
    for raw in lines:
        record = json.loads(raw)
        validate_record(record)

    rendered = stats.render()
    assert "Total examples" in rendered
    assert "60" in rendered


@pytest.mark.slow
def test_training_loop_completes_one_step(
    finetune_cfg: FineTuneConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke test: one optimisation step on tiny data using a tiny model on CPU.

    Skipped by default in CI — opt in with ``pytest -m slow``.
    """
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")

    monkeypatch.setenv("FINETUNE_DEVICE", "cpu")
    monkeypatch.setenv("FINETUNE_BASE_MODEL", "sshleifer/tiny-gpt2")
    monkeypatch.setenv("FINETUNE_EPOCHS", "1")
    monkeypatch.setenv("FINETUNE_BATCH_SIZE", "1")
    monkeypatch.setenv("FINETUNE_LORA_R", "4")
    get_finetune_config.cache_clear()
    cfg = get_finetune_config()
    build_dataset(cfg, shuffle=False)

    from policypilot.finetune.trainer import run_training

    result = run_training(cfg)
    assert result.adapter_dir.exists()
    assert result.metrics_path.exists()
    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics["examples"] == 60
    get_finetune_config.cache_clear()
