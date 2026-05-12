"""Plotly HTML report generator for PolicyPilot evaluations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policypilot.evaluation.ragas_eval import CaseResult


def render_html_report(
    results: list[CaseResult], aggregate: dict[str, float], out_path: Path
) -> Path:
    """Render an interactive HTML report and write it to ``out_path``."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # Pass-rate by category
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r.passed)
    categories = sorted(by_cat)
    pass_rates = [sum(by_cat[c]) / len(by_cat[c]) for c in categories]

    # Radar of available metrics
    radar_metrics = {k: v for k, v in aggregate.items() if 0.0 <= v <= 1.0}
    radar_labels = list(radar_metrics)
    radar_values = [radar_metrics[k] for k in radar_labels]
    if radar_labels:
        radar_labels.append(radar_labels[0])
        radar_values.append(radar_values[0])

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "polar"}, {"type": "xy"}]],
        subplot_titles=("Quality metrics", "Pass-rate by category"),
    )

    if radar_labels:
        fig.add_trace(
            go.Scatterpolar(
                r=radar_values,
                theta=radar_labels,
                fill="toself",
                name="Metrics",
                line={"color": "#2E86AB"},
            ),
            row=1,
            col=1,
        )
        fig.update_polars(radialaxis={"range": [0, 1], "visible": True})

    fig.add_trace(
        go.Bar(
            x=categories,
            y=pass_rates,
            marker_color="#2E86AB",
            name="Pass rate",
            text=[f"{p:.0%}" for p in pass_rates],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(range=[0, 1.05], row=1, col=2)

    fig.update_layout(
        title="PolicyPilot — Evaluation Report",
        showlegend=False,
        height=520,
        template="plotly_white",
    )

    rows_html = "\n".join(
        "<tr>"
        f"<td>{r.id}</td><td>{r.category}</td><td>{r.difficulty}</td>"
        f"<td>{_esc(r.question)}</td>"
        f"<td>{_esc(r.answer[:200])}{'…' if len(r.answer) > 200 else ''}</td>"
        f"<td>{r.themes_hit}/{r.themes_total}</td>"
        f"<td>{'✓' if r.passed else '✗'}</td>"
        "</tr>"
        for r in results
    )
    table_html = (
        "<table border='1' cellpadding='6' cellspacing='0' "
        "style='border-collapse:collapse;font-family:sans-serif;font-size:13px;width:100%'>"
        "<thead style='background:#f0f0f0'><tr>"
        "<th>ID</th><th>Category</th><th>Difficulty</th><th>Question</th>"
        "<th>Answer (truncated)</th><th>Themes</th><th>Pass</th>"
        "</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
    )

    summary_html = (
        "<ul>" + "".join(f"<li><b>{k}</b>: {v:.3f}</li>" for k, v in aggregate.items()) + "</ul>"
    )

    chart_html = fig.to_html(include_plotlyjs="cdn", full_html=False)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>PolicyPilot Evaluation Report</title>
<style>body{{font-family:sans-serif;max-width:1200px;margin:24px auto;padding:0 16px}}</style>
</head><body>
<h1>PolicyPilot — Evaluation Report</h1>
<h2>Summary</h2>{summary_html}
<h2>Charts</h2>{chart_html}
<h2>Per-case results</h2>{table_html}
</body></html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
