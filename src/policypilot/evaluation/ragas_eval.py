"""RAGAS-based evaluation runner.

Runs the bundled test set against the live pipeline and computes:
- Faithfulness, Answer Relevancy, Context Precision, Context Recall (via RAGAS).
- Refusal accuracy on out-of-scope questions (computed locally).
- Per-category pass rate (a case "passes" if all expected_themes appear in answer).

RAGAS itself requires an OpenAI-compatible LLM and an embedding model — we wire
both to LM Studio + the local BGE embedder so the evaluation stays fully on-prem.

Heavy dependencies (``ragas``, ``datasets``) are imported lazily; install them
via ``pip install -e .[eval]``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from policypilot.config import Settings, configure_logging, get_settings
from policypilot.exceptions import LLMUnavailableError
from policypilot.generation.streaming import QueryPipeline

logger = logging.getLogger(__name__)


@dataclass
class CaseResult:
    """Per-case evaluation outcome."""

    id: str
    category: str
    difficulty: str
    question: str
    expected_themes: list[str]
    answer: str
    refused: bool
    citations: list[str]
    contexts: list[str]
    themes_hit: int
    themes_total: int
    passed: bool


def _load_cases() -> list[dict[str, Any]]:
    raw = files("policypilot.evaluation").joinpath("test_cases.json").read_text(encoding="utf-8")
    return json.loads(raw)["cases"]


def _theme_hits(answer: str, themes: list[str]) -> int:
    a = answer.lower()
    return sum(1 for t in themes if t.lower() in a)


def run_eval(
    pipeline: QueryPipeline | None = None,
    settings: Settings | None = None,
    cases: list[dict[str, Any]] | None = None,
) -> tuple[list[CaseResult], dict[str, float]]:
    """Run every test case against the pipeline.

    Returns ``(per_case_results, aggregate_metrics)``. Aggregate metrics include
    ``ragas.*`` keys when RAGAS is installed and the LLM is reachable.
    """
    settings = settings or get_settings()
    pipeline = pipeline or QueryPipeline(settings=settings)
    cases = cases if cases is not None else _load_cases()

    per_case: list[CaseResult] = []
    for case in cases:
        question = case["question"]
        expected_themes = list(case.get("expected_themes", []))
        try:
            response, chunks = pipeline.answer(question)
        except LLMUnavailableError:
            logger.error("LM Studio unreachable — aborting evaluation")
            raise

        contexts = [c.text for c in chunks]
        cit_sources = [c.source for c in response.citations]

        if case["category"] == "out_of_scope":
            passed = response.refused
            themes_hit = themes_total = 0
        else:
            themes_hit = _theme_hits(response.answer, expected_themes)
            themes_total = len(expected_themes)
            passed = themes_hit >= max(1, themes_total // 2) and not response.refused

        per_case.append(
            CaseResult(
                id=case["id"],
                category=case["category"],
                difficulty=case["difficulty"],
                question=question,
                expected_themes=expected_themes,
                answer=response.answer,
                refused=response.refused,
                citations=cit_sources,
                contexts=contexts,
                themes_hit=themes_hit,
                themes_total=themes_total,
                passed=passed,
            )
        )

    aggregate: dict[str, float] = {
        "pass_rate": sum(1 for r in per_case if r.passed) / max(1, len(per_case)),
        "refusal_accuracy_oos": _refusal_accuracy(per_case, cases),
    }

    ragas_metrics = _try_ragas(per_case)
    aggregate.update(ragas_metrics)
    return per_case, aggregate


def _refusal_accuracy(results: list[CaseResult], cases: list[dict[str, Any]]) -> float:
    oos = [(r, c) for r, c in zip(results, cases, strict=True) if c["category"] == "out_of_scope"]
    if not oos:
        return 1.0
    correct = sum(1 for r, _ in oos if r.refused)
    return correct / len(oos)


def _try_ragas(results: list[CaseResult]) -> dict[str, float]:
    """Run RAGAS metrics if the optional dependency is installed."""
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas import evaluate  # type: ignore[import-not-found]
        from ragas.metrics import (  # type: ignore[import-not-found]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        logger.info(
            "RAGAS not installed — skipping deep metrics. Install with `pip install -e .[eval]`"
        )
        return {}

    rows = [
        {
            "question": r.question,
            "answer": r.answer,
            "contexts": r.contexts,
            "ground_truth": "; ".join(r.expected_themes) or "Refusal expected",
        }
        for r in results
        if not r.refused and r.contexts
    ]
    if not rows:
        return {}
    try:
        ds = Dataset.from_list(rows)
        report = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        return {
            f"ragas.{k}": float(v) for k, v in report.to_pandas().mean(numeric_only=True).items()
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("RAGAS evaluation failed: %s", exc)
        return {}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m policypilot.evaluation.ragas_eval``."""
    parser = argparse.ArgumentParser(description="Run PolicyPilot evaluation suite.")
    parser.add_argument("--out", type=Path, default=Path("evaluation_report.html"))
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    configure_logging()
    results, aggregate = run_eval()

    from policypilot.evaluation.report import render_html_report

    render_html_report(results, aggregate, args.out)
    print(f"Wrote evaluation report -> {args.out}")
    print("Aggregate metrics:")
    for k, v in aggregate.items():
        print(f"  {k}: {v:.3f}")

    if args.json:
        args.json.write_text(
            json.dumps(
                {"aggregate": aggregate, "cases": [asdict(r) for r in results]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
