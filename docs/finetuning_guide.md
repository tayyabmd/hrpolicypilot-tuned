# Fine-Tuning Guide

PolicyPilot ships with a complete LoRA-based parameter-efficient fine-tuning
pipeline that customises **how** the model speaks — its tone, citation
format, and refusal patterns — without touching **what** it knows. Knowledge
remains the responsibility of the RAG layer.

---

## 1. When to Fine-Tune

Fine-tune when you need:

- **Tone consistency** — every response should feel warm, professional, and
  recognisably "your brand".
- **Specific refusal patterns** — graceful redirections to internal teams
  rather than generic "I can't help" responses.
- **Brand-specific terminology** — e.g. "team members" instead of
  "employees", or specific product / department names.
- **Citation format adherence** — every answer in `[filename §section]`
  format, no exceptions.

**Do NOT fine-tune for factual knowledge** — that belongs to RAG. If the
handbook changes, re-ingest it; if the brand voice changes, re-train.
Keeping these layers independent is what makes the system maintainable.

---

## 2. Hardware Requirements

| Tested on        | Apple Silicon M1 Max, 64 GB unified memory       |
| ---------------- | ------------------------------------------------ |
| Recommended      | Apple Silicon, 32 GB+ unified memory             |
| Minimum          | 24 GB RAM (smaller batch size; longer training)  |
| GPU alternatives | NVIDIA RTX 3090/4090 with bitsandbytes 4-bit QLoRA |

On Apple Silicon we use **bf16** rather than 4-bit QLoRA because
`bitsandbytes` has poor MPS support. With 64 GB unified memory the full
8 B base model fits comfortably without quantisation during training.

Estimated training runtime on M1 Max 64 GB: **45–60 minutes** for the
bundled 60-example dataset over 3 epochs.

---

## 3. Full Walkthrough

```bash
# 1. Authenticate to Hugging Face (one-time)
huggingface-cli login

# 2. Download Llama-3.1-8B-Instruct safetensors (~16 GB)
python scripts/finetune.py download-base

# 3. (Optional) edit the templates under
#    src/policypilot/finetune/templates/
#    The defaults work out of the box.

# 4. Merge templates into a single training JSONL
python scripts/finetune.py build-dataset

# 5. Run LoRA training (45–60 min on M1 Max 64GB)
python scripts/finetune.py train

# 6. Merge adapter into base + quantize to GGUF Q4_K_M
python scripts/finetune.py export-gguf

# 7. Install in LM Studio
python scripts/finetune.py install-lm-studio --auto-install

# 8. Restart LM Studio and select "policypilot-tuned" in the model picker.

# 9. Evaluate base vs tuned (you'll be prompted to switch models in LM Studio)
python scripts/finetune.py evaluate \
    --before meta-llama-3.1-8b-instruct \
    --after  policypilot-tuned

# 10. Open docs/finetune_results.html in a browser.
```

The end-to-end pipeline is also available as one command:

```bash
python scripts/finetune.py all --auto-install \
    --before meta-llama-3.1-8b-instruct \
    --after  policypilot-tuned
```

---

## 4. Customising for Your Use Case

### Writing good tone examples

| DO                                                    | DON'T                                              |
| ----------------------------------------------------- | -------------------------------------------------- |
| Acknowledge the question first                        | Jump straight to the policy                        |
| Use "team members"                                    | Use generic "employees" or "users"                 |
| Cite the source as `[filename §section]`              | Skip citations or use `[Source N]`                 |
| Offer a relevant follow-up question                   | End abruptly                                       |
| Match the user's emotional register                   | Stay clinical for sensitive topics                 |

### Writing good refusal examples

| DO                                                    | DON'T                                              |
| ----------------------------------------------------- | -------------------------------------------------- |
| Redirect to the right internal resource               | Say "I can't help" and stop                        |
| Be brief — 1–2 sentences is enough                    | Be preachy or moralising                           |
| Acknowledge the legitimacy of the question            | Make the user feel judged                          |
| Use "outside my scope" framing                        | Use "I'm not allowed to" framing                   |

### How many examples do you need?

| Examples | Outcome                                                            |
| -------- | ------------------------------------------------------------------ |
| 60       | Minimum for noticeable behavioural shift (this repo's default).    |
| 200      | Recommended for production — tone is consistent across edge cases. |
| 1 000+   | Diminishing returns; consider full fine-tuning instead of LoRA.    |

### When to do multiple training rounds

- **First round** — broad tone + refusal coverage with the bundled templates.
- **Second round** — review the eval HTML report; for each category where
  the tuned model still underperforms, add 5–10 targeted examples and
  retrain. Use `--resume` to continue from the latest checkpoint.

---

## 5. Troubleshooting

| Symptom                                | Likely cause + fix                                                     |
| -------------------------------------- | ---------------------------------------------------------------------- |
| `RuntimeError: out of memory`          | Reduce `FINETUNE_BATCH_SIZE` (e.g. to 2) and/or enable gradient checkpointing in `trainer.py`. |
| `MPS not available`                    | Verify `python -c "import torch; print(torch.backends.mps.is_available())"` returns `True`. Update PyTorch if needed. |
| Trained model produces gibberish       | Learning rate is too high. Try `FINETUNE_LEARNING_RATE=1e-4`.          |
| Tuned model is *worse* than base       | Overfitting on small dataset. Reduce `FINETUNE_EPOCHS=2` or add more examples. |
| `convert_hf_to_gguf.py: not found`     | The first export run clones llama.cpp; ensure `git` is on PATH.        |
| `llama-quantize: not found` after build | Ensure CMake and Apple's command-line tools are installed.            |
| `huggingface_hub.LocalTokenNotFoundError` | Run `huggingface-cli login` and paste a read token from huggingface.co/settings/tokens. |

---

## 6. Results Template

After running `python scripts/finetune.py evaluate`, fill this in:

| Metric                | Base Llama 3.1 8B | PolicyPilot-Tuned | Δ        |
| --------------------- | ----------------- | ----------------- | -------- |
| Tone consistency      |                   |                   |          |
| Citation format       |                   |                   |          |
| Refusal quality       |                   |                   |          |
| Hallucination rate    |                   |                   |          |
| Overall pass rate     |                   |                   |          |

Detailed per-case responses and Plotly charts are in
[`finetune_results.html`](finetune_results.html) (generated after the
first evaluation run).
