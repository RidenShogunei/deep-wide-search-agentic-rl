"""Pilot metrics aggregation (separate Gold / Evidence / ABD fields)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


METRIC_KEYS = [
    "final_em",
    "gold_doc_hit@k",
    "evidence_doc_hit@k",
    "abd_hit@k",
    "answer_visible@512",
    "next_hop_evidence_hit",
    "report_evidence_retention",
]


def classify_episode_outcome(
    *,
    final_answer: str,
    answered_by_main_action: bool,
    n_search: int,
    reports: list[dict[str, Any]] | None,
    is_correct: bool,
    n_sub_sessions: int = 0,
) -> tuple[str | None, list[str]]:
    """Deterministic end-of-episode outcome (not sticky mid-episode tags).

    Returns (failure_type, quality_flags).
    failure_type is None on clean success (correct + searched + Main ANSWER).
    """
    reports = reports or []
    flags: list[str] = []
    if int(n_search) <= 0:
        flags.append("no_search")
    if int(n_sub_sessions) > 0:
        weak = 0
        for row in reports:
            rep = row.get("report") if isinstance(row, dict) else None
            if not isinstance(rep, dict):
                weak += 1
                continue
            status = str(rep.get("status") or "").upper()
            finding = str(rep.get("answer_or_finding") or "").strip()
            claims = rep.get("claims") or []
            if status == "FAILED" or (not finding and not claims):
                weak += 1
        if weak == len(reports) and reports:
            flags.append("sub_all_reports_weak")
        elif weak:
            flags.append("sub_some_reports_weak")
    if not answered_by_main_action:
        if (final_answer or "").strip():
            flags.append("main_fallback_answer")
        else:
            flags.append("main_empty_answer")

    ans = (final_answer or "").strip()
    if not ans:
        return "main_no_answer", flags
    if not answered_by_main_action and "main_fallback_answer" in flags:
        # Prefer describing process issue when EM happens to be right.
        if not is_correct:
            return "main_no_answer", flags
    if "sub_all_reports_weak" in flags and int(n_sub_sessions) > 0 and not is_correct:
        return "sub_no_report", flags
    if not is_correct:
        return "wrong_answer", flags
    if "no_search" in flags:
        # Correct without retrieval — not a hard failure, but not process-clean.
        return "answered_without_search", flags
    return None, flags


def load_summaries(traj_dir: str | Path) -> list[dict[str, Any]]:
    traj_dir = Path(traj_dir)
    rows = []
    for p in sorted(traj_dir.glob("*.summary.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def reclassify_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Recompute failure_type/flags on an existing summary (no API calls)."""
    m = dict(summary.get("metrics") or {})
    reports = summary.get("reports") or []
    final_answer = str(m.get("final_answer") or "").strip()
    # Empty answers cannot be EM (evaluator substring quirk).
    raw_em = float(m.get("final_em") or 0.0) >= 0.5
    is_correct = raw_em and bool(final_answer)

    answered = m.get("answered_by_main_action")
    if answered is None:
        # Legacy sticky tags: main_no_answer + non-empty answer ⇒ fallback extract.
        old_ft = str(m.get("failure_type") or "")
        if not final_answer:
            answered = False
        elif old_ft == "main_no_answer":
            answered = False
        else:
            answered = True

    failure, flags = classify_episode_outcome(
        final_answer=final_answer,
        answered_by_main_action=bool(answered),
        n_search=int(m.get("n_search") or 0),
        reports=reports,
        is_correct=is_correct,
        n_sub_sessions=int(m.get("n_sub_sessions") or 0),
    )
    m["final_em"] = 1.0 if is_correct else 0.0
    m["failure_type"] = failure
    m["quality_flags"] = flags
    m["answered_by_main_action"] = bool(answered)
    summary = dict(summary)
    summary["metrics"] = m
    return summary


def aggregate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(summaries)
    if n == 0:
        return {"n": 0}
    sums: dict[str, float] = defaultdict(float)
    searches = []
    main_rounds = []
    sub_sessions = []
    tokens_prompt = 0
    tokens_completion = 0
    failures: Counter[str] = Counter()
    failure_cases: dict[str, str] = {}
    flag_counts: Counter[str] = Counter()

    for s in summaries:
        s = reclassify_summary(s)
        m = s.get("metrics") or {}
        for k in METRIC_KEYS:
            sums[k] += float(m.get(k) or 0.0)
        searches.append(int(m.get("n_search") or 0))
        main_rounds.append(int(m.get("n_main_rounds") or 0))
        sub_sessions.append(int(m.get("n_sub_sessions") or 0))
        usage = m.get("token_usage") or {}
        tokens_prompt += int(usage.get("prompt_tokens") or 0)
        tokens_completion += int(usage.get("completion_tokens") or 0)
        ft = m.get("failure_type")
        if ft:
            failures[str(ft)] += 1
            failure_cases.setdefault(str(ft), s.get("episode_id"))
        for fl in m.get("quality_flags") or []:
            flag_counts[str(fl)] += 1

    means = {k: (sums[k] / n) for k in METRIC_KEYS}
    return {
        "n": n,
        "means": means,
        "avg_n_search": sum(searches) / n,
        "avg_main_rounds": sum(main_rounds) / n,
        "avg_sub_sessions": sum(sub_sessions) / n,
        "token_usage_total": {
            "prompt_tokens": tokens_prompt,
            "completion_tokens": tokens_completion,
        },
        # Rough cost placeholder — fill from provider pricing later.
        "api_cost_estimate_usd": None,
        "failure_counts": dict(failures),
        "failure_example_episode_ids": failure_cases,
        "quality_flag_counts": dict(flag_counts),
        "success_rate_em": means.get("final_em", 0.0),
        "process_clean_rate": sum(
            1
            for s in summaries
            if reclassify_summary(s).get("metrics", {}).get("failure_type") is None
        )
        / n,
    }



def write_report(
    traj_dir: str | Path,
    out_path: str | Path,
    *,
    audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summaries = load_summaries(traj_dir)
    report = aggregate(summaries)
    report["audit"] = audit
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
