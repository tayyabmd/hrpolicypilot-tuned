"""LoRA fine-tuning pipeline for behavioral customization of the local LLM.

This package handles HOW PolicyPilot speaks (tone, citation format, refusal
patterns). It does NOT inject knowledge — that responsibility belongs to the
RAG layer. Re-train when brand voice changes; re-ingest when policies change.
"""

from policypilot.finetune.config import FineTuneConfig, get_finetune_config

__all__ = ["FineTuneConfig", "get_finetune_config"]
