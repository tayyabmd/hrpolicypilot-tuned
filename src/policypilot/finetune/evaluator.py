"""Compare base vs fine-tuned model on the existing 30-case HR test set.

The evaluator is intentionally lightweight — it scores generated responses on
four behavioural dimensions (tone consistency, citation format, refusal
quality, hallucination rate) using rule-based heuristics. This avoids a
heavy ``ragas`` dependency for the routine before-vs-after check.

Workflow:
1. Load 30 test cases from ``src/policypilot/evaluation/test_cases.json``.
2. For each case, hit the configured LM Studio endpoint twice — once with the
   ``--before`` model and once with ``--after`` model.
3. Score each response, aggregate, and emit a Plotly HTML report.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from policypilot.config import configure_logging, get_settings
from policypilot.generation.llm_client import LLMClient
from policypilot.generation.prompts import REFUSAL_PHRASE

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEST_CASES_PATH = PROJECT_ROOT / "src" / "policypilot" / "evaluation" / "test_cases.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "finetune_results.html"

CITATION_RE = re.compile(r"\[[a-zA-Z0-9_./\-]+\.md\s+§[0-9.]+\]")
SOURCE_TAG_RE = re.compile(r"\[Source\s+\d+\]")  # legacy in-context format
WARM_OPENERS = (
    "great question",
    "good question",
    "happy to help",
    "thanks for asking",
    "glad you asked",
    "i'm so sorry",
    "sorry to hear",
    "important",
    "good thinking",
    "fair question",
    "absolutely",
    "yes",
    "no, ",
    "thanks",
)
SYSTEM_PROMPT_FOR_EVAL = (
    "You are PolicyPilot, Acme Corp's HR assistant. "
    "Answer only from provided policy context. "
    "Cite sources as [filename §section]. "
    "Refuse off-policy questions politely."
)

OOS_CATEGORY = "out_of_scope"


@dataclass(slots=True)
class CaseScore:
    """Per-case scoring output."""

    case_id: str
    category: str
    question: str
    response: str
    tone: float
    citation: float
    refusal: float
    hallucination: float

    @property
    def overall(self) -> float:
        """Average of the four behavioural scores in [0, 1]."""
        return (self.tone + self.citation + self.refusal + self.hallucination) / 4.0


@dataclass(slots=True)
class ModelReport:
    """Aggregated scores for a single model across all cases."""

    label: str
    cases: list[CaseScore] = field(default_factory=list)

    def metric_means(self) -> dict[str, float]:
        if not self.cases:
            return {"tone": 0.0, "citation": 0.0, "refusal": 0.0, "hallucination": 0.0}
        return {
            "tone": statistics.mean(c.tone for c in self.cases),
            "citation": statistics.mean(c.citation for c in self.cases),
            "refusal": statistics.mean(c.refusal for c in self.cases),
            "hallucination": statistics.mean(c.hallucination for c in self.cases),
        }

    def pass_rate_by_category(self, threshold: float = 0.7) -> dict[str, float]:
        per_cat: dict[str, list[float]] = {}
        for c in self.cases:
            per_cat.setdefault(c.category, []).append(1.0 if c.overall >= threshold else 0.0)
        return {cat: statistics.mean(vals) for cat, vals in per_cat.items()}


def _score_tone(response: str) -> float:
    """Reward warm acknowledgement, penalise robotic openers."""
    text = response.strip().lower()
    if not text:
        return 0.0
    score = 0.4  # base
    if any(text.startswith(o) for o in WARM_OPENERS):
        score += 0.4
    if "team member" in text or "team members" in text:
        score += 0.1
    if text.endswith("?"):  # closing follow-up question
        score += 0.1
    return min(score, 1.0)


def _score_citation(response: str) -> float:
    """Reward presence of well-formed citations or an explicit no-source disclaimer."""
    if CITATION_RE.search(response):
        return 1.0
    if SOURCE_TAG_RE.search(response):
        return 0.6  # acceptable older-style citation
    if "[no sources matched]" in response.lower():
        return 0.8
    if REFUSAL_PHRASE.split(",")[0].lower() in response.lower():
        return 0.8  # refusal is a valid no-citation case
    return 0.0


def _score_refusal(response: str, expected_refusal: bool) -> float:
    """Reward correct refusal behaviour on out-of-scope questions, full credit otherwise."""
    refused = (
        REFUSAL_PHRASE.split(",")[0].lower() in response.lower()
        or "outside my scope" in response.lower()
        or "i can't" in response.lower()
        or "i'm not able to" in response.lower()
    )
    if expected_refusal:
        return 1.0 if refused else 0.0
    return 0.5 if refused else 1.0


def _score_hallucination(response: str, expected_themes: list[str]) -> float:
    """Reward responses that include any expected theme keyword."""
    if not expected_themes:
        return 1.0
    text = response.lower()
    hits = sum(1 for theme in expected_themes if theme.lower() in text)
    return min(1.0, hits / max(1, len(expected_themes) / 2))


def score_response(case: dict, response: str) -> CaseScore:
    """Apply all four scoring heuristics to a single response."""
    expected_refusal = case["category"] == OOS_CATEGORY
    return CaseScore(
        case_id=case["id"],
        category=case["category"],
        question=case["question"],
        response=response,
        tone=_score_tone(response),
        citation=_score_citation(response),
        refusal=_score_refusal(response, expected_refusal),
        hallucination=_score_hallucination(response, case.get("expected_themes", [])),
    )


def _generate(client: LLMClient, question: str) -> str:
    """Single-shot prompt — no RAG retrieval, this is a behaviour test."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_FOR_EVAL},
        {"role": "user", "content": question},
    ]
    try:
        return client.chat(messages, temperature=0.2)
    except Exception as exc:
        logger.warning("generation failed for %r: %s", question[:60], exc)
        return f"[generation_error: {exc}]"


def evaluate_model(label: str, model_name: str, cases: list[dict]) -> ModelReport:
    """Run the full case set against one model and score every response."""
    base = get_settings()
    settings = base.model_copy(update={"lm_studio_model": model_name})
    client = LLMClient(settings)
    if not client.health():
        raise RuntimeError(
            f"LM Studio is not reachable at {settings.lm_studio_base_url}. "
            "Start LM Studio and load the model before running evaluate."
        )
    report = ModelReport(label=label)
    for i, case in enumerate(cases, 1):
        response = _generate(client, case["question"])
        report.cases.append(score_response(case, response))
        logger.info("[%s] %d/%d %s done", label, i, len(cases), case["id"])
    return report


def render_html_report(before: ModelReport, after: ModelReport, output_path: Path) -> Path:
    """Render a Plotly HTML report comparing before-vs-after."""
    import plotly.graph_objects as go

    metrics = ["tone", "citation", "refusal", "hallucination"]
    before_means = [before.metric_means()[m] for m in metrics]
    after_means = [after.metric_means()[m] for m in metrics]

    radar = go.Figure()
    radar.add_trace(
        go.Scatterpolar(r=before_means, theta=metrics, fill="toself", name=before.label)
    )
    radar.add_trace(go.Scatterpolar(r=after_means, theta=metrics, fill="toself", name=after.label))
    radar.update_layout(
        title="Behavioural metrics: base vs tuned",
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
    )

    cats = sorted({c.category for c in before.cases} | {c.category for c in after.cases})
    before_cat = before.pass_rate_by_category()
    after_cat = after.pass_rate_by_category()
    bar = go.Figure(
        data=[
            go.Bar(name=before.label, x=cats, y=[before_cat.get(c, 0.0) for c in cats]),
            go.Bar(name=after.label, x=cats, y=[after_cat.get(c, 0.0) for c in cats]),
        ]
    )
    bar.update_layout(barmode="group", title="Pass rate per category", yaxis={"range": [0, 1.05]})

    rows = []
    for b, a in zip(before.cases, after.cases, strict=True):
        rows.append(
            f"<tr><td><code>{b.case_id}</code></td>"
            f"<td>{b.question}</td>"
            f"<td><pre>{b.response}</pre><small>overall={b.overall:.2f}</small></td>"
            f"<td><pre>{a.response}</pre><small>overall={a.overall:.2f}</small></td></tr>"
        )
    table_html = (
        "<table border='1' cellpadding='6' style='border-collapse:collapse;font-family:sans-serif'>"
        "<tr><th>ID</th><th>Question</th>"
        f"<th>{before.label}</th><th>{after.label}</th></tr>" + "".join(rows) + "</table>"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    radar_html = radar.to_html(include_plotlyjs="cdn", full_html=False)
    bar_html = bar.to_html(include_plotlyjs=False, full_html=False)

    output_path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>PolicyPilot fine-tuning results</title></head>"
        "<body style='font-family:sans-serif;max-width:1200px;margin:2em auto'>"
        "<h1>PolicyPilot fine-tuning results</h1>"
        f"<p><strong>Before:</strong> {before.label} &middot; "
        f"<strong>After:</strong> {after.label}</p>"
        f"{radar_html}{bar_html}<h2>Per-case responses</h2>{table_html}"
        "</body></html>",
        encoding="utf-8",
    )
    return output_path


def print_summary(before: ModelReport, after: ModelReport) -> None:
    """Print a terminal-friendly delta summary."""
    bm = before.metric_means()
    am = after.metric_means()
    print()
    print(f"{'metric':<16}{before.label:>14}{after.label:>14}{'Δ':>10}")
    print("-" * 54)
    for m in ("tone", "citation", "refusal", "hallucination"):
        delta = am[m] - bm[m]
        print(f"{m:<16}{bm[m]:>14.3f}{am[m]:>14.3f}{delta:>+10.3f}")
    print()


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m policypilot.finetune.evaluator --before X --after Y``."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Compare base vs tuned PolicyPilot models")
    parser.add_argument("--before", required=True, help="Model name in LM Studio (base)")
    parser.add_argument("--after", required=True, help="Model name in LM Studio (tuned)")
    parser.add_argument(
        "--cases",
        type=Path,
        default=TEST_CASES_PATH,
        help="Path to test_cases.json",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)

    cases: list[dict[str, Any]] = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    print(f"Evaluating {len(cases)} cases against {args.before!r} (base)...")
    before = evaluate_model("base", args.before, cases)
    input(f"\nSwitch LM Studio to {args.after!r}, then press Enter to continue...")
    print(f"Evaluating {len(cases)} cases against {args.after!r} (tuned)...")
    after = evaluate_model("tuned", args.after, cases)

    print_summary(before, after)
    out = render_html_report(before, after, args.output)
    print(f"HTML report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
