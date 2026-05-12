"""Single CLI entry point for the PolicyPilot fine-tuning pipeline.

Subcommands:
    download-base     Download Llama-3.1-8B-Instruct from Hugging Face.
    build-dataset     Merge tone/refusal/format JSONL templates into one file.
    train             Run the LoRA training loop.
    export-gguf       Merge adapter into base + quantize to Q4_K_M GGUF.
    install-lm-studio Copy the GGUF into the LM Studio models directory.
    evaluate          Compare base vs tuned model on the 30-case test set.
    all               Run the entire pipeline end-to-end with timing.

Usage:
    python scripts/finetune.py <subcommand> [--help]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

from policypilot.config import configure_logging
from policypilot.finetune.config import get_finetune_config

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f" {title}")
    print("=" * 72)


def cmd_download_base(_args: argparse.Namespace) -> int:
    """Run scripts/download_base_model.py."""
    _banner("STAGE 1/6 — download base model")
    script = PROJECT_ROOT / "scripts" / "download_base_model.py"
    return subprocess.run([sys.executable, str(script)], check=False).returncode


def cmd_build_dataset(_args: argparse.Namespace) -> int:
    """Merge templates into one training JSONL and print stats."""
    _banner("STAGE 2/6 — build training dataset")
    from policypilot.finetune.dataset_builder import build_dataset

    cfg = get_finetune_config()
    stats = build_dataset(cfg)
    print(f"\nTraining file written to: {cfg.training_data}")
    print(stats.render())
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Run the LoRA training loop."""
    _banner("STAGE 3/6 — LoRA training")
    from policypilot.finetune.trainer import run_training

    cfg = get_finetune_config()
    result = run_training(cfg, resume_from_checkpoint=args.resume)
    print(f"\nAdapter saved to : {result.adapter_dir}")
    print(f"Metrics saved to : {result.metrics_path}")
    print(f"Train runtime    : {result.train_runtime_seconds:.1f} s")
    if result.train_loss is not None:
        print(f"Final train loss : {result.train_loss:.4f}")
    print(f"Examples trained : {result.examples}")
    return 0


def cmd_export_gguf(_args: argparse.Namespace) -> int:
    """Merge adapter and quantize to GGUF Q4_K_M."""
    _banner("STAGE 4/6 — merge + GGUF export + quantize")
    from policypilot.finetune.exporter import export_full

    result = export_full()
    print(f"\nMerged HF model    : {result.merged_dir}")
    print(f"f16 GGUF           : {result.gguf_f16_path}")
    print(f"Q4_K_M quantized   : {result.gguf_quantized_path}")
    print(f"Quantized size     : {result.quantized_size_bytes / 1e9:.2f} GB")
    return 0


def cmd_install_lm_studio(args: argparse.Namespace) -> int:
    """Either copy GGUF to LM Studio models dir, or print manual instructions."""
    _banner("STAGE 5/6 — install in LM Studio")
    from policypilot.finetune.exporter import install_to_lm_studio, lm_studio_models_dir

    cfg = get_finetune_config()
    if args.auto_install:
        target = install_to_lm_studio(cfg)
        print(f"\nCopied to: {target}")
        print("Restart LM Studio and the new model will appear in the model picker.")
    else:
        target_dir = lm_studio_models_dir() / "policypilot"
        print("\nManual install — copy this file:")
        print(f"  {cfg.gguf_path}")
        print("to:")
        print(f"  {target_dir}/")
        print("\nThen restart LM Studio. (Or re-run with --auto-install to do it for you.)")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run the base-vs-tuned evaluator."""
    _banner("STAGE 6/6 — evaluate base vs tuned")
    from policypilot.finetune.evaluator import main as evaluator_main

    return evaluator_main(["--before", args.before, "--after", args.after])


def cmd_all(args: argparse.Namespace) -> int:
    """Run every stage in order with per-stage timing."""
    stages = [
        ("download-base", cmd_download_base, argparse.Namespace()),
        ("build-dataset", cmd_build_dataset, argparse.Namespace()),
        ("train", cmd_train, argparse.Namespace(resume=False)),
        ("export-gguf", cmd_export_gguf, argparse.Namespace()),
        (
            "install-lm-studio",
            cmd_install_lm_studio,
            argparse.Namespace(auto_install=args.auto_install),
        ),
        (
            "evaluate",
            cmd_evaluate,
            argparse.Namespace(before=args.before, after=args.after),
        ),
    ]
    overall_start = time.time()
    for name, func, sub_args in stages:
        start = time.time()
        rc = func(sub_args)
        elapsed = time.time() - start
        print(f"\n[{name}] completed in {elapsed:.1f} s (exit {rc})")
        if rc != 0:
            print(f"\nABORT: stage {name!r} failed with exit code {rc}")
            return rc
    print(f"\nALL STAGES COMPLETE — total elapsed {time.time() - overall_start:.1f} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse CLI."""
    p = argparse.ArgumentParser(
        prog="finetune",
        description="PolicyPilot LoRA fine-tuning pipeline.",
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>")

    sub.add_parser("download-base", help="Download Llama-3.1-8B-Instruct safetensors").set_defaults(
        func=cmd_download_base
    )
    sub.add_parser("build-dataset", help="Merge templates into training JSONL").set_defaults(
        func=cmd_build_dataset
    )

    train_p = sub.add_parser("train", help="Run LoRA training")
    train_p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    train_p.set_defaults(func=cmd_train)

    sub.add_parser("export-gguf", help="Merge + quantize to GGUF Q4_K_M").set_defaults(
        func=cmd_export_gguf
    )

    inst_p = sub.add_parser("install-lm-studio", help="Install GGUF into LM Studio")
    inst_p.add_argument(
        "--auto-install", action="store_true", help="Copy GGUF automatically (default: print path)"
    )
    inst_p.set_defaults(func=cmd_install_lm_studio)

    eval_p = sub.add_parser("evaluate", help="Compare base vs tuned model")
    eval_p.add_argument("--before", required=True, help="Base model name in LM Studio")
    eval_p.add_argument("--after", required=True, help="Tuned model name in LM Studio")
    eval_p.set_defaults(func=cmd_evaluate)

    all_p = sub.add_parser("all", help="Run the entire pipeline end-to-end")
    all_p.add_argument("--before", default="meta-llama-3.1-8b-instruct")
    all_p.add_argument("--after", default="policypilot-tuned")
    all_p.add_argument("--auto-install", action="store_true")
    all_p.set_defaults(func=cmd_all)

    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
