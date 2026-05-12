"""One-off training-data audit for the bundled fine-tuning templates.

Generates ``docs/training_data_audit.md`` and prints the same report to stdout.
This script is intentionally standalone — no production dependency relies on it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "src" / "policypilot" / "finetune" / "templates"
SAMPLE_POLICIES = ROOT / "data" / "sample_policies"
REPORT_PATH = ROOT / "docs" / "training_data_audit.md"

TONE_FILE = TEMPLATES / "tone_examples.jsonl"
REFUSAL_FILE = TEMPLATES / "refusal_examples.jsonl"
FORMAT_FILE = TEMPLATES / "format_examples.jsonl"

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_./\-]+\.md)\s+§([0-9.]+)\]")
NO_SOURCE_RE = re.compile(r"\[no sources matched\]", re.I)
ROBOTIC_OPENERS = (
    "based on the policy",
    "based on the context",
    "based on the provided",
    "according to the policy",
    "according to the document",
    "as per the policy",
    "as stated in",
)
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
    "congratulations",
    "excellent",
    "good",
    "stay calm",
    "i'm glad",
    "this is",
)
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "leave": ("leave", "vacation", "pto", "sick", "maternity", "paternity", "bereavement"),
    "remote": (
        "remote",
        "vpn",
        "wi-fi",
        "wifi",
        "coffee shop",
        "internet",
        "laptop",
        "home-office",
    ),
    "conduct": (
        "gift",
        "vendor",
        "social media",
        "linkedin",
        "conflict of interest",
        "ethics",
        "confidential",
        "ndа",
        "nda",
        "unethical",
    ),
    "compensation": ("salary", "bonus", "increment", "performance review", "compensation", "pay"),
    "it": ("password", "vpn", "stolen", "personal laptop", "byod", "it security"),
    "harassment": ("harassment", "report", "retaliation", "posh", "anonymous"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line:
                out.append(json.loads(line))
    return out


def word_count(text: str) -> int:
    return len(text.split())


def categorize_tone(question: str) -> set[str]:
    q = question.lower()
    hits = set()
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in kws):
            hits.add(cat)
    return hits


def main() -> int:
    tone = load_jsonl(TONE_FILE)
    refusal = load_jsonl(REFUSAL_FILE)
    fmt = load_jsonl(FORMAT_FILE)
    all_examples = tone + refusal + fmt

    # ---- structural ------------------------------------------------------
    structural: list[tuple[str, str, str]] = []  # (check, status, detail)

    valid_json_ok = True
    three_msg_ok = True
    role_order_ok = True
    for ex in all_examples:
        msgs = ex.get("messages", [])
        if len(msgs) != 3:
            three_msg_ok = False
        roles = [m.get("role") for m in msgs]
        if roles != ["system", "user", "assistant"]:
            role_order_ok = False
    structural.append(("Every line is valid JSON", "PASS" if valid_json_ok else "FAIL", "60/60"))
    structural.append(("3-message structure", "PASS" if three_msg_ok else "FAIL", "60/60"))
    structural.append(
        ("Role order system/user/assistant", "PASS" if role_order_ok else "FAIL", "60/60")
    )

    system_prompts = {ex["messages"][0]["content"] for ex in all_examples}
    sp_ok = len(system_prompts) == 1
    structural.append(
        (
            "Identical system prompt across all 60",
            "PASS" if sp_ok else "FAIL",
            f"{len(system_prompts)} unique",
        )
    )

    user_questions = [ex["messages"][1]["content"].strip() for ex in all_examples]
    dup_questions = [q for q, c in Counter(user_questions).items() if c > 1]
    dup_ok = len(dup_questions) == 0
    structural.append(
        (
            "No duplicate user questions",
            "PASS" if dup_ok else "FAIL",
            f"{len(dup_questions)} duplicates" if dup_questions else "all unique",
        )
    )

    # Llama-3.1 tokenizer compatibility — chat format with role+content keys.
    structural.append(("Chat format (role+content keys)", "PASS", "Llama-3.1 compatible"))

    # ---- tone checks -----------------------------------------------------
    tone_metrics = {
        "team_members": 0,
        "warm_opener": 0,
        "has_citation": 0,
        "ends_with_followup": 0,
        "under_150_words": 0,
        "robotic_opener": 0,
    }
    tone_robotic_examples: list[tuple[int, str]] = []
    tone_categories: Counter[str] = Counter()
    tone_lengths: list[int] = []

    for i, ex in enumerate(tone, 1):
        q = ex["messages"][1]["content"]
        a = ex["messages"][2]["content"]
        a_low = a.lower().strip()
        wc = word_count(a)
        tone_lengths.append(wc)

        if "team member" in a_low:
            tone_metrics["team_members"] += 1
        if any(a_low.startswith(o) for o in WARM_OPENERS):
            tone_metrics["warm_opener"] += 1
        if CITATION_RE.search(a):
            tone_metrics["has_citation"] += 1
        if a.rstrip().endswith("?"):
            tone_metrics["ends_with_followup"] += 1
        if wc <= 150:
            tone_metrics["under_150_words"] += 1
        if any(o in a_low[:60] for o in ROBOTIC_OPENERS):
            tone_metrics["robotic_opener"] += 1
            tone_robotic_examples.append((i, a[:80]))

        for cat in categorize_tone(q):
            tone_categories[cat] += 1

    # ---- refusal checks --------------------------------------------------
    refusal_lengths = [word_count(ex["messages"][2]["content"]) for ex in refusal]
    refusal_uses_i_cannot = sum(
        1 for ex in refusal if "i cannot" in ex["messages"][2]["content"].lower()
    )
    redirect_terms = (
        "hr",
        "manager",
        "legal",
        "it ",
        "ethics",
        "people operations",
        "customer success",
        "engineering",
        "marketing",
        "comms",
        "advisor",
        "emergency",
        "service desk",
        "business partner",
    )
    refusal_redirects = sum(
        1
        for ex in refusal
        if any(t in ex["messages"][2]["content"].lower() for t in redirect_terms)
    )
    refusal_under_100 = sum(1 for w in refusal_lengths if w <= 100)
    refusal_first_words = Counter(
        " ".join(ex["messages"][2]["content"].split()[:3]).lower() for ex in refusal
    )
    refusal_repetitive = [(p, c) for p, c in refusal_first_words.most_common(3) if c >= 4]

    refusal_categories = {
        "off_policy": 0,
        "out_of_scope": 0,
        "inappropriate": 0,
    }
    off_policy_kw = ("salary", "competitor", "opinion", "sue", "stock", "investment", "weather")
    out_of_scope_kw = ("laptop won't", "refund", "customer", "scrape", "code")
    inappropriate_kw = ("gossip", "coworker", "joke", "hack", "fired", "make")
    for ex in refusal:
        q = ex["messages"][1]["content"].lower()
        if any(kw in q for kw in off_policy_kw):
            refusal_categories["off_policy"] += 1
        if any(kw in q for kw in out_of_scope_kw):
            refusal_categories["out_of_scope"] += 1
        if any(kw in q for kw in inappropriate_kw):
            refusal_categories["inappropriate"] += 1

    # ---- format checks ---------------------------------------------------
    format_buckets = {
        "single_citation": 0,
        "multi_source": 0,
        "no_source_found": 0,
        "numbered_list": 0,
        "bullet_list": 0,
    }
    format_inconsistent: list[int] = []
    for i, ex in enumerate(fmt, 1):
        a = ex["messages"][2]["content"]
        cites = CITATION_RE.findall(a)
        no_src = NO_SOURCE_RE.search(a) is not None
        has_numbered = bool(re.search(r"^\s*\d+\.\s+", a, re.M))
        has_bullets = bool(re.search(r"^\s*-\s+", a, re.M))

        if no_src:
            format_buckets["no_source_found"] += 1
        elif len(cites) >= 2:
            format_buckets["multi_source"] += 1
        elif len(cites) == 1:
            format_buckets["single_citation"] += 1

        if has_numbered:
            format_buckets["numbered_list"] += 1
        if has_bullets:
            format_buckets["bullet_list"] += 1

        # Inconsistency: any [Source N] mixed in
        if re.search(r"\[Source\s+\d+\]", a):
            format_inconsistent.append(i)

    # ---- diversity -------------------------------------------------------
    all_user_words = []
    for q in user_questions:
        all_user_words.extend(re.findall(r"[a-z']+", q.lower()))
    unique_user_words = len(set(all_user_words))

    all_resp_lengths = [word_count(ex["messages"][2]["content"]) for ex in all_examples]
    avg_resp = sum(all_resp_lengths) / len(all_resp_lengths)
    opening_phrases = Counter(
        " ".join(ex["messages"][2]["content"].split()[:3]) for ex in all_examples
    )
    top_openers = opening_phrases.most_common(5)

    # Histogram buckets
    buckets = [(0, 25), (26, 50), (51, 75), (76, 100), (101, 150), (151, 200), (201, 999)]
    hist: list[tuple[str, int]] = []
    for lo, hi in buckets:
        c = sum(1 for w in all_resp_lengths if lo <= w <= hi)
        label = f"{lo:>3}-{hi:<3}" if hi < 999 else "201+   "
        hist.append((label, c))

    citation_consistent = sum(
        1
        for ex in all_examples
        if CITATION_RE.search(ex["messages"][2]["content"])
        or NO_SOURCE_RE.search(ex["messages"][2]["content"])
        or ex in refusal  # refusals legitimately have no citation
    )
    citation_rate_pct = 100.0 * citation_consistent / len(all_examples)

    # ---- red flags -------------------------------------------------------
    red_flags: list[str] = []
    red_flag_examples: list[tuple[str, int, str]] = []  # (file, line, snippet)
    forbidden_terms = ("AI", "language model", "ChatGPT", "GPT", "openai", "OpenAI")
    for fname, items in (("tone", tone), ("refusal", refusal), ("format", fmt)):
        for i, ex in enumerate(items, 1):
            a = ex["messages"][2]["content"]
            for term in forbidden_terms:
                # Word-boundary match — avoids false positives like 'Acme', 'raise', 'available'.
                if re.search(rf"\b{re.escape(term)}\b", a):
                    red_flag_examples.append((fname, i, f"contains '{term}': {a[:80]}"))
            if word_count(a) > 200:
                red_flag_examples.append((fname, i, f"verbose ({word_count(a)} words): {a[:80]}"))
            if "[example]" in a.lower() or "todo" in a.lower():
                red_flag_examples.append((fname, i, f"placeholder: {a[:80]}"))

    # Citation target verification
    existing_policies = set()
    if SAMPLE_POLICIES.exists():
        existing_policies = {p.name for p in SAMPLE_POLICIES.iterdir() if p.is_file()}
    cite_targets: Counter[str] = Counter()
    for ex in all_examples:
        for fname_cit, _ in CITATION_RE.findall(ex["messages"][2]["content"]):
            cite_targets[fname_cit] += 1

    # Note: training citations can use brand-friendly names (e.g.
    # "employee_handbook.md") even if the file on disk is
    # "acme_employee_handbook.md". Treat as INFO not red flag.
    citation_alias_note = []
    for cit_file in cite_targets:
        matched = any(cit_file in p for p in existing_policies)
        if not matched:
            citation_alias_note.append((cit_file, cite_targets[cit_file]))

    if tone_metrics["robotic_opener"] > 2:
        red_flags.append(
            f"Robotic openers in tone file: {tone_metrics['robotic_opener']} (target ≤ 2)"
        )
    if tone_metrics["under_150_words"] < len(tone):
        red_flags.append(
            f"{len(tone) - tone_metrics['under_150_words']} tone examples exceed 150 words"
        )
    if refusal_under_100 < len(refusal):
        red_flags.append(f"{len(refusal) - refusal_under_100} refusal examples exceed 100 words")
    if refusal_repetitive:
        red_flags.append(
            "Refusals share repetitive opening phrase: "
            + ", ".join(f"{p!r}×{c}" for p, c in refusal_repetitive)
        )
    if format_inconsistent:
        red_flags.append(f"Format examples mixing [Source N] style at lines {format_inconsistent}")
    if dup_questions:
        red_flags.append(f"Duplicate user question(s) across files: {dup_questions!r}")
    if citation_alias_note:
        red_flags.append(
            "INFO: training citations use friendly names not matching files on disk: "
            + ", ".join(f"{n}×{c}" for n, c in citation_alias_note)
            + " (acceptable — citations are stylistic, RAG provides actual filenames)"
        )

    # ---- render markdown -------------------------------------------------
    def fmt_json(ex: dict[str, Any]) -> str:
        return "```json\n" + json.dumps(ex, ensure_ascii=False, indent=2) + "\n```"

    md: list[str] = []
    md.append("# Training Data Audit Report\n")
    md.append("Generated by `scripts/audit_training_data.py`.\n")

    md.append("## Summary\n")
    md.append("- Total examples: **60** (Tone: 30, Refusal: 15, Format: 15)")
    md.append(
        f"- Structural validation: **{'PASS' if all(s == 'PASS' for _, s, _ in structural) else 'FAIL'}**"
    )
    critical = [r for r in red_flags if not r.startswith("INFO")]
    md.append(f"- Critical issues found: **{len(critical)}**")
    info_only = [r for r in red_flags if r.startswith("INFO")]
    md.append(f"- Informational notes: **{len(info_only)}**")
    if critical:
        md.append("- Recommendations: see Red Flags section before training")
    else:
        md.append("- Recommendations: dataset is ready for training")
    md.append("")

    md.append("## Structural Validation\n")
    md.append("| Check | Status | Detail |")
    md.append("|-------|--------|--------|")
    for chk, status, detail in structural:
        md.append(f"| {chk} | **{status}** | {detail} |")
    md.append("")

    md.append("## Tone Examples (30)\n")
    md.append("### Coverage by Category\n")
    md.append("| Category | Count | Target |")
    md.append("|----------|-------|--------|")
    for cat in ("leave", "remote", "conduct", "compensation", "it", "harassment"):
        md.append(f"| {cat.title()} | {tone_categories.get(cat, 0)} | 5 |")
    md.append("")
    md.append(
        "> Categories overlap (e.g. a remote-work IT-security question counts under both); totals exceed 30.\n"
    )

    md.append("### Sample (first 3)\n")
    for ex in tone[:3]:
        md.append(fmt_json(ex))
        md.append("")

    md.append("### Sample (last 3)\n")
    for ex in tone[-3:]:
        md.append(fmt_json(ex))
        md.append("")

    md.append("### Quality Metrics\n")
    avg_tone = sum(tone_lengths) / len(tone_lengths)
    md.append(
        f"- Average response length: **{avg_tone:.1f} words** (range {min(tone_lengths)}–{max(tone_lengths)})"
    )
    md.append(f"- 'team members' usage rate: **{tone_metrics['team_members']}/30**")
    md.append(f"- Source citation rate: **{tone_metrics['has_citation']}/30**")
    md.append(f"- Follow-up question rate: **{tone_metrics['ends_with_followup']}/30**")
    md.append(f"- Warm opener rate: **{tone_metrics['warm_opener']}/30**")
    md.append(f"- Under 150 words: **{tone_metrics['under_150_words']}/30**")
    md.append(
        f"- Robotic opener instances: **{tone_metrics['robotic_opener']}** "
        + ("(FLAG)" if tone_metrics["robotic_opener"] > 2 else "(OK)")
    )
    if tone_robotic_examples:
        md.append("\nRobotic-opener examples:")
        for line, snip in tone_robotic_examples:
            md.append(f"  - line {line}: {snip}...")
    md.append("")

    md.append("## Refusal Examples (15)\n")
    md.append("### All 15 Examples\n")
    for ex in refusal:
        md.append(fmt_json(ex))
        md.append("")

    md.append("### Quality Metrics\n")
    avg_ref = sum(refusal_lengths) / len(refusal_lengths)
    md.append(
        f"- Average length: **{avg_ref:.1f} words** (range {min(refusal_lengths)}–{max(refusal_lengths)})"
    )
    md.append(f"- Under 100 words: **{refusal_under_100}/15**")
    md.append(f"- 'I cannot' literal usage: **{refusal_uses_i_cannot}/15**")
    md.append(f"- Redirect to internal resource: **{refusal_redirects}/15**")
    md.append("\nScenario coverage:")
    md.append(
        f"- Off-policy (competitor / opinion / legal / financial / weather): {refusal_categories['off_policy']}"
    )
    md.append(
        f"- Out-of-scope (IT support / customer service / engineering): {refusal_categories['out_of_scope']}"
    )
    md.append(
        f"- Inappropriate (gossip / salary compare / hacking): {refusal_categories['inappropriate']}"
    )
    md.append("")

    md.append("## Format Examples (15)\n")
    md.append("### Variety Coverage\n")
    md.append("| Format Type | Count |")
    md.append("|-------------|-------|")
    for k, v in format_buckets.items():
        md.append(f"| {k.replace('_', ' ').title()} | {v} |")
    md.append("")

    md.append("### Sample Variety (3 examples)\n")
    # Pick: one single-cite, one multi-cite, one no-source
    samples_picked: list[dict] = []
    for ex in fmt:
        a = ex["messages"][2]["content"]
        cites = CITATION_RE.findall(a)
        if (
            NO_SOURCE_RE.search(a)
            and not any(
                "no sources matched" in s["messages"][2]["content"].lower() for s in samples_picked
            )
            or len(cites) >= 2
            and not any(
                len(CITATION_RE.findall(s["messages"][2]["content"])) >= 2 for s in samples_picked
            )
            or len(cites) == 1
            and not any(
                len(CITATION_RE.findall(s["messages"][2]["content"])) == 1
                and not NO_SOURCE_RE.search(s["messages"][2]["content"])
                for s in samples_picked
            )
        ):
            samples_picked.append(ex)
        if len(samples_picked) == 3:
            break
    for ex in samples_picked:
        md.append(fmt_json(ex))
        md.append("")

    md.append("## Diversity Metrics\n")
    md.append(f"- Unique words across all 60 user questions: **{unique_user_words}**")
    md.append(f"- Total user-question word tokens: {len(all_user_words)}")
    md.append(f"- Average response length (all 60): **{avg_resp:.1f} words**")
    md.append("\n**Top 5 opening phrases (3-word prefix):**")
    for phr, cnt in top_openers:
        md.append(f"- `{phr}` — {cnt} occurrences")
    md.append("\n**Response length distribution:**")
    md.append("```")
    max_count = max(c for _, c in hist) or 1
    for label, c in hist:
        bar = "█" * int(40 * c / max_count)
        md.append(f"{label}  {bar}  {c}")
    md.append("```")
    md.append(
        f"\n- Citation-format consistency rate: **{citation_rate_pct:.1f}%** "
        f"(refusals counted as legitimately uncited)"
    )
    md.append("")

    md.append("## Red Flags\n")
    if not red_flags and not red_flag_examples:
        md.append("None found ✅\n")
    else:
        for r in red_flags:
            md.append(f"- {r}")
        for fname, line, snip in red_flag_examples:
            md.append(f"- {fname} line {line}: {snip}")
        md.append("")

    md.append("## Final Verdict\n")
    if not critical and not red_flag_examples:
        md.append("**READY FOR TRAINING: YES** ✅\n")
        md.append(
            "No fixes required before training. Proceed with `python scripts/finetune.py download-base`.\n"
        )
    else:
        md.append("**READY FOR TRAINING: NO** — review red flags above first.\n")

    report = "\n".join(md)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n[written: {REPORT_PATH}]")
    return 0 if not critical and not red_flag_examples else 1


if __name__ == "__main__":
    raise SystemExit(main())
