"""Download the base model (Llama-3.1-8B-Instruct safetensors) from Hugging Face.

Performs three pre-flight checks before downloading:

1. ``huggingface_hub`` is installed (auto-installs if missing).
2. The user is authenticated (``huggingface-cli login``).
3. At least 25 GB of free disk space is available.

Usage:
    python scripts/download_base_model.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "models" / "base" / "llama-3.1-8b-instruct"
MIN_FREE_GB = 25.0


def ensure_huggingface_hub() -> None:
    """Install ``huggingface_hub`` on demand if it isn't importable."""
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("huggingface_hub not found — installing...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.25"],
            check=True,
        )


def check_authentication() -> None:
    """Exit with clear instructions if the user is not logged in."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import LocalTokenNotFoundError

    try:
        info = HfApi().whoami()
        print(f"  Authenticated as: {info.get('name', '<unknown>')}")
    except LocalTokenNotFoundError:
        print(
            "ERROR: not logged in to Hugging Face.\n\n"
            "Run this first:\n"
            "    huggingface-cli login\n\n"
            "Then paste your access token from https://huggingface.co/settings/tokens",
            file=sys.stderr,
        )
        sys.exit(2)
    except Exception as exc:
        print(f"ERROR: HuggingFace auth check failed: {exc}", file=sys.stderr)
        sys.exit(2)


def check_disk_space(target: Path) -> None:
    """Warn (do not block) when free space is below ``MIN_FREE_GB``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target.parent).free / (1024**3)
    print(f"  Free disk space: {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        print(
            f"  WARNING: less than {MIN_FREE_GB:.0f} GB free — "
            "Llama-3.1-8B safetensors needs ~16 GB plus headroom for conversion.",
            file=sys.stderr,
        )


def verify_download(target: Path) -> None:
    """Verify that real safetensors weights (not just GGUF) landed on disk."""
    safetensors = list(target.rglob("*.safetensors"))
    if not safetensors:
        print(
            f"ERROR: no .safetensors files found in {target}\n"
            "The download may have only fetched GGUF files; we need the full HF checkpoint.",
            file=sys.stderr,
        )
        sys.exit(3)
    total_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    file_count = sum(1 for _ in target.rglob("*") if _.is_file())
    print(
        f"  Verified: {len(safetensors)} safetensors shard(s), "
        f"{file_count} files total, {total_bytes / 1e9:.2f} GB."
    )


def main() -> int:
    """Download and verify the base model."""
    print("PolicyPilot — base model download")
    print(f"Target repo : {REPO_ID}")
    print(f"Target dir  : {TARGET_DIR}")
    print()

    print("[1/4] Checking huggingface_hub...")
    ensure_huggingface_hub()

    print("[2/4] Checking Hugging Face authentication...")
    check_authentication()

    print("[3/4] Checking disk space...")
    check_disk_space(TARGET_DIR)

    print("[4/4] Downloading (this can take 10-25 minutes on first run)...")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(TARGET_DIR),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.gguf", "original/*"],
    )
    verify_download(TARGET_DIR)

    print("\nSUCCESS — base model is ready.\n")
    print("Next steps:")
    print("  1. python scripts/finetune.py build-dataset")
    print("  2. python scripts/finetune.py train")
    print("  3. python scripts/finetune.py export-gguf")
    print("  4. python scripts/finetune.py install-lm-studio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
