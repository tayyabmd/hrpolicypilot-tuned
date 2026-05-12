"""Fine-tuning configuration.

All values can be overridden via ``FINETUNE_*`` environment variables (see
``.env.example``). Defaults are tuned for an Apple Silicon M1 Max with 64 GB
unified memory training Llama-3.1-8B-Instruct with LoRA in bf16.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FineTuneConfig(BaseSettings):
    """Strongly typed LoRA fine-tuning settings."""

    model_config = SettingsConfigDict(
        env_prefix="FINETUNE_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Paths ---
    base_model: Path = Field(default=Path("./models/base/llama-3.1-8b-instruct"))
    output_dir: Path = Field(default=Path("./models/policypilot-tuned"))
    training_data: Path = Field(default=Path("./data/training/policypilot_train.jsonl"))
    templates_dir: Path = Field(
        default=Path(__file__).resolve().parent / "templates",
    )

    # --- LoRA hyper-parameters ---
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)

    # --- Training hyper-parameters ---
    learning_rate: float = Field(default=2e-4, gt=0.0)
    epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=4, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=2, ge=1, le=64)
    warmup_steps: int = Field(default=10, ge=0, le=1000)
    logging_steps: int = Field(default=5, ge=1, le=1000)
    max_seq_length: int = Field(default=2048, ge=128, le=8192)

    # --- Hardware ---
    device: str = Field(default="mps")  # mps | cuda | cpu
    bf16: bool = Field(default=True)

    @property
    def adapter_dir(self) -> Path:
        """Where the trained LoRA adapter is saved."""
        return self.output_dir / "adapter"

    @property
    def merged_dir(self) -> Path:
        """Where the merged (base + adapter) model is saved before GGUF export."""
        return self.output_dir / "merged"

    @property
    def gguf_path(self) -> Path:
        """Final quantized GGUF file ready for LM Studio."""
        return self.output_dir / "policypilot-tuned.Q4_K_M.gguf"

    @property
    def metrics_path(self) -> Path:
        """Where training metrics are written."""
        return self.output_dir / "metrics.json"

    @property
    def target_modules(self) -> list[str]:
        """LoRA target modules for Llama-style transformers."""
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def ensure_directories(self) -> None:
        """Create output directories on demand."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.training_data.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_finetune_config() -> FineTuneConfig:
    """Return the cached process-wide fine-tuning config."""
    return FineTuneConfig()
