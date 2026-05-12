"""Export a trained PolicyPilot LoRA adapter to a GGUF file for LM Studio.

Two-stage pipeline:

1. **Merge** — load base model + adapter, call ``merge_and_unload()``, write
   the merged HF checkpoint to ``cfg.merged_dir``.
2. **GGUF convert + quantize** — invoke ``llama.cpp``'s ``convert_hf_to_gguf.py``
   to produce an f16 GGUF, then ``llama-quantize`` to compress to ``Q4_K_M``.

llama.cpp is fetched on demand into ``./tools/llama.cpp/`` if not already
present.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from policypilot.finetune.config import FineTuneConfig, get_finetune_config

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LLAMA_CPP_DIR = PROJECT_ROOT / "tools" / "llama.cpp"
LLAMA_CPP_REPO = "https://github.com/ggerganov/llama.cpp.git"


@dataclass(slots=True)
class ExportResult:
    """Summary of an export run."""

    merged_dir: Path
    gguf_f16_path: Path
    gguf_quantized_path: Path
    quantized_size_bytes: int


def merge_adapter(cfg: FineTuneConfig | None = None) -> Path:
    """Merge the trained LoRA adapter into the base model.

    Returns the directory containing the merged HuggingFace checkpoint.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or get_finetune_config()
    if not cfg.adapter_dir.exists():
        raise FileNotFoundError(f"Adapter not found at {cfg.adapter_dir}. Run training first.")

    # Idempotency: skip if a complete merged checkpoint already exists.
    if (cfg.merged_dir / "config.json").exists() and any(
        cfg.merged_dir.glob("model*.safetensors*")
    ):
        logger.info("merged checkpoint already present at %s — skipping merge", cfg.merged_dir)
        return cfg.merged_dir

    logger.info("loading base model from %s", cfg.base_model)
    base = AutoModelForCausalLM.from_pretrained(str(cfg.base_model), low_cpu_mem_usage=True)

    logger.info("loading adapter from %s", cfg.adapter_dir)
    merged = PeftModel.from_pretrained(base, str(cfg.adapter_dir))

    logger.info("merging adapter weights into base...")
    merged = merged.merge_and_unload()

    cfg.merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(cfg.merged_dir), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(cfg.base_model))
    tokenizer.save_pretrained(str(cfg.merged_dir))

    logger.info("merged checkpoint written to %s", cfg.merged_dir)
    return cfg.merged_dir


def ensure_llama_cpp() -> Path:
    """Clone (and lightly build) llama.cpp into ``./tools/llama.cpp`` if missing."""
    if LLAMA_CPP_DIR.exists() and (LLAMA_CPP_DIR / "convert_hf_to_gguf.py").exists():
        return LLAMA_CPP_DIR

    LLAMA_CPP_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not LLAMA_CPP_DIR.exists():
        logger.info("cloning llama.cpp -> %s", LLAMA_CPP_DIR)
        subprocess.run(
            ["git", "clone", "--depth", "1", LLAMA_CPP_REPO, str(LLAMA_CPP_DIR)],
            check=True,
        )

    # Install python deps required by convert_hf_to_gguf.py.
    req = LLAMA_CPP_DIR / "requirements.txt"
    if req.exists():
        logger.info("installing llama.cpp python requirements")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(req)],
            check=True,
        )
    return LLAMA_CPP_DIR


def _build_quantize_binary(llama_dir: Path) -> Path:
    """Build the ``llama-quantize`` CLI if it is not already present."""
    candidates = [
        llama_dir / "build" / "bin" / "llama-quantize",
        llama_dir / "llama-quantize",
        llama_dir / "build" / "bin" / "quantize",
    ]
    for c in candidates:
        if c.exists():
            return c

    logger.info("building llama.cpp (cmake) — this may take a couple of minutes")
    build_dir = llama_dir / "build"
    build_dir.mkdir(exist_ok=True)
    subprocess.run(
        ["cmake", "-S", str(llama_dir), "-B", str(build_dir), "-DLLAMA_METAL=ON"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-quantize", "--config", "Release"],
        check=True,
    )
    for c in candidates:
        if c.exists():
            return c
    raise RuntimeError("Failed to locate llama-quantize binary after build")


def convert_to_gguf(cfg: FineTuneConfig | None = None) -> ExportResult:
    """Convert the merged HF checkpoint to f16 GGUF, then quantize to Q4_K_M."""
    cfg = cfg or get_finetune_config()
    if not cfg.merged_dir.exists():
        raise FileNotFoundError(
            f"Merged model not found at {cfg.merged_dir}. Run merge_adapter first."
        )

    llama_dir = ensure_llama_cpp()
    convert_script = llama_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found at {convert_script}")

    f16_path = cfg.output_dir / "policypilot-tuned.f16.gguf"
    if f16_path.exists() and f16_path.stat().st_size > 1_000_000_000:
        logger.info("f16 GGUF already present at %s — skipping conversion", f16_path)
    else:
        logger.info("converting merged HF model -> f16 GGUF at %s", f16_path)
        subprocess.run(
            [
                sys.executable,
                str(convert_script),
                str(cfg.merged_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ],
            check=True,
        )

    quantize_bin = _build_quantize_binary(llama_dir)
    logger.info("quantizing %s -> %s (Q4_K_M)", f16_path.name, cfg.gguf_path.name)
    subprocess.run(
        [str(quantize_bin), str(f16_path), str(cfg.gguf_path), "Q4_K_M"],
        check=True,
    )

    size = cfg.gguf_path.stat().st_size
    logger.info("quantized GGUF written: %s (%.2f GB)", cfg.gguf_path, size / 1e9)
    return ExportResult(
        merged_dir=cfg.merged_dir,
        gguf_f16_path=f16_path,
        gguf_quantized_path=cfg.gguf_path,
        quantized_size_bytes=size,
    )


def export_full(cfg: FineTuneConfig | None = None) -> ExportResult:
    """Run merge + convert + quantize end-to-end."""
    cfg = cfg or get_finetune_config()
    merge_adapter(cfg)
    return convert_to_gguf(cfg)


def lm_studio_models_dir() -> Path:
    """Return the user's LM Studio models directory (macOS / Linux / Windows).

    LM Studio scans ``~/.lmstudio/models/<publisher>/<model>/`` on all platforms.
    """
    if sys.platform.startswith("win"):
        return Path(os.environ.get("USERPROFILE", "~")) / ".lmstudio" / "models"
    return Path.home() / ".lmstudio" / "models"


def install_to_lm_studio(cfg: FineTuneConfig | None = None) -> Path:
    """Copy the quantized GGUF into the LM Studio models directory."""
    cfg = cfg or get_finetune_config()
    if not cfg.gguf_path.exists():
        raise FileNotFoundError(f"GGUF not found at {cfg.gguf_path}. Run export-gguf first.")

    # LM Studio expects <publisher>/<model-folder>/<file>.gguf
    target_dir = lm_studio_models_dir() / "policypilot" / "policypilot-tuned-GGUF"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / cfg.gguf_path.name.replace(".Q4_K_M.gguf", "-Q4_K_M.gguf")
    logger.info("copying %s -> %s", cfg.gguf_path, target)
    shutil.copy2(cfg.gguf_path, target)
    return target
