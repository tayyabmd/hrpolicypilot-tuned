"""LoRA fine-tuning of a Llama-style model with the HuggingFace stack.

We deliberately use plain ``transformers + peft + trl`` rather than Unsloth.
On Apple Silicon, most of Unsloth's speed-ups are CUDA-only; the standard
HF stack works reliably on MPS with bf16 and 64 GB unified memory.

Imports of the heavy ML stack are done lazily inside ``run_training`` so that
this module can be imported in tests and CI without ``transformers`` installed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from policypilot.finetune.config import FineTuneConfig, get_finetune_config

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingResult:
    """Summary of a completed training run."""

    adapter_dir: Path
    metrics_path: Path
    train_runtime_seconds: float
    train_loss: float | None
    examples: int


def _select_device(requested: str) -> str:
    """Pick a real torch device, falling back to CPU when accelerator is missing."""
    import torch

    if requested == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        logger.warning("MPS requested but unavailable — falling back to CPU")
        return "cpu"
    if requested == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but unavailable — falling back to CPU")
        return "cpu"
    return "cpu"


def _load_model_and_tokenizer(cfg: FineTuneConfig, device: str) -> tuple[Any, Any]:
    """Load the base model and tokenizer with the chat template applied."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not cfg.base_model.exists():
        raise FileNotFoundError(
            f"Base model directory not found: {cfg.base_model}\n"
            "Run: python scripts/finetune.py download-base"
        )

    logger.info("loading tokenizer from %s", cfg.base_model)
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.base_model), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if cfg.bf16 and device != "cpu" else torch.float32
    logger.info("loading base model in dtype=%s on device=%s", dtype, device)
    model = AutoModelForCausalLM.from_pretrained(
        str(cfg.base_model),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    # MPS/CPU: explicit move (no device_map="auto" since accelerate dispatches to CPU otherwise).
    model.to(device)
    model.config.use_cache = False
    return model, tokenizer


def _wrap_with_lora(model: Any, cfg: FineTuneConfig) -> Any:
    """Apply a PEFT LoRA adapter to the base model."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    logger.info(
        "LoRA applied: trainable=%s total=%s (%.4f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100.0 * trainable / max(total, 1),
    )
    return model


def run_training(
    cfg: FineTuneConfig | None = None,
    *,
    resume_from_checkpoint: bool = False,
) -> TrainingResult:
    """Execute the full LoRA training loop.

    Args:
        cfg: Optional override; defaults to env-loaded config.
        resume_from_checkpoint: When ``True`` resume from the most recent
            checkpoint inside the output directory.

    Returns:
        ``TrainingResult`` summarising adapter location and metrics.
    """
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    cfg = cfg or get_finetune_config()
    cfg.ensure_directories()

    if not cfg.training_data.exists():
        raise FileNotFoundError(
            f"Training data not found: {cfg.training_data}\n"
            "Run: python scripts/finetune.py build-dataset"
        )

    device = _select_device(cfg.device)
    model, tokenizer = _load_model_and_tokenizer(cfg, device)
    model = _wrap_with_lora(model, cfg)

    logger.info("loading training dataset from %s", cfg.training_data)
    dataset = load_dataset("json", data_files=str(cfg.training_data), split="train")
    n_examples = len(dataset)
    logger.info("training set size: %d examples", n_examples)

    # Pre-render the chat template into a single "text" column so SFTTrainer
    # works regardless of TRL's evolving conversational auto-detection.
    def _render(example: dict[str, Any]) -> dict[str, str]:
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
        }

    dataset = dataset.map(_render, remove_columns=dataset.column_names)

    sft_cfg = SFTConfig(
        output_dir=str(cfg.adapter_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        max_seq_length=cfg.max_seq_length,
        bf16=(cfg.bf16 and device != "cpu"),
        optim="adamw_torch",
        report_to=[],
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    start = time.time()
    train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint or None)
    runtime = time.time() - start

    # Save final adapter weights to the canonical adapter directory.
    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(cfg.adapter_dir))
    tokenizer.save_pretrained(str(cfg.adapter_dir))

    metrics: dict[str, Any] = {
        "examples": n_examples,
        "epochs": cfg.epochs,
        "device": device,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "train_runtime_seconds": runtime,
        "train_loss": getattr(train_output, "training_loss", None),
    }
    cfg.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("metrics written to %s", cfg.metrics_path)

    return TrainingResult(
        adapter_dir=cfg.adapter_dir,
        metrics_path=cfg.metrics_path,
        train_runtime_seconds=runtime,
        train_loss=metrics.get("train_loss"),
        examples=n_examples,
    )
