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


def load_summaries(traj_dir: str | Path) -> list[dict[str, Any]]:
    traj_dir = Path(traj_dir)
    rows = []
    for p in sorted(traj_dir.glob("*.summary.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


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

    for s in summaries:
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
        elif float(m.get("final_em") or 0) < 0.5:
            failures["wrong_answer"] += 1
            failure_cases.setdefault("wrong_answer", s.get("episode_id"))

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
        "success_rate_em": means.get("final_em", 0.0),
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
