#!/usr/bin/env python3
"""Analyze live interface-ablation holdout vs BC golddoc baseline.

For each eval JSONL row, load trajectory and score:
  answer_in_snippets / answer_in_report / gold_doc_hit / n_get_document / EM

Example:
  python scripts/analyze_iface_eval.py \\
    --baseline outputs/eval_golddoc_holdout.jsonl \\
    --arms outputs/eval_iface_snip2048_holdout.jsonl \\
            outputs/eval_iface_autodoc_holdout.jsonl \\
            outputs/eval_iface_getdoc_holdout.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from rl.spawn_pref_metrics import evidence_score


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _traj_metrics(traj_path: str | None, gold: str, task: dict[str, Any]) -> dict[str, Any]:
    if not traj_path:
        return {}
    p = Path(traj_path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return {"traj_missing": True}
    ep = json.loads(p.read_text(encoding="utf-8"))
    tool_calls: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    n_getdoc = 0
    for step in ep.get("steps") or []:
        if step.get("role") != "sub":
            continue
        tcs = step.get("tool_calls") or []
        tool_calls.extend(tcs)
        n_getdoc += sum(1 for tc in tcs if (tc.get("name") or "") == "get_document")
        rep = step.get("report")
        if isinstance(rep, dict):
            reports.append(rep)
    # Merge reports into one blob for answer_in_report
    merged = {
        "claims": [],
        "evidence": [],
        "sources": [],
    }
    for r in reports:
        for k in ("claims", "evidence", "sources"):
            v = r.get(k)
            if isinstance(v, list):
                merged[k].extend(v)
            elif v:
                merged[k].append(v)
    m = evidence_score(
        gold=gold, tool_calls=tool_calls, report=merged, task=task
    )
    m["n_get_document"] = n_getdoc
    m["n_sub_steps"] = sum(1 for s in (ep.get("steps") or []) if s.get("role") == "sub")
    meta = ep.get("meta") or {}
    m["traj_gold_doc_hit"] = float(meta.get("gold_doc_hit") or 0.0)
    return m


def _arm_stats(
    name: str,
    rows: list[dict[str, Any]],
    tasks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    scored = [r for r in rows if not r.get("error")]
    n = len(scored)
    n_ok = sum(1 for r in scored if r.get("correct"))
    snip = rep = gdoc = getdoc = 0
    enriched = 0
    for r in scored:
        qid = str(r.get("query_id"))
        task = tasks.get(qid) or {}
        gold = str(r.get("gold_answer") or task.get("answer") or "")
        m = _traj_metrics(r.get("trajectory_path"), gold, task)
        if m and not m.get("traj_missing"):
            enriched += 1
            snip += int(bool(m.get("answer_in_snippets")))
            rep += int(bool(m.get("answer_in_report")))
            gdoc += int(bool(m.get("gold_doc_hit") or m.get("traj_gold_doc_hit")))
            getdoc += int(m.get("n_get_document") or 0)
        else:
            # fallback to eval row fields
            gdoc += int(float(r.get("gold_doc_hit") or 0.0) >= 0.5)
            getdoc += int(r.get("n_get_document") or 0)
    return {
        "name": name,
        "n": n,
        "n_correct": n_ok,
        "accuracy": n_ok / n if n else 0.0,
        "n_enriched": enriched,
        "frac_answer_in_snippets": snip / enriched if enriched else None,
        "frac_answer_in_report": rep / enriched if enriched else None,
        "frac_gold_doc_hit": gdoc / n if n else 0.0,
        "mean_n_get_document": getdoc / n if n else 0.0,
        "correct_ids": sorted(
            str(r["query_id"]) for r in scored if r.get("correct")
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "outputs" / "eval_golddoc_holdout.jsonl",
    )
    ap.add_argument("--arms", type=Path, nargs="*", default=[])
    ap.add_argument(
        "--decrypted",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "iface_ablation_summary.json",
    )
    args = ap.parse_args()

    tasks = {str(t.get("query_id")): t for t in load_decrypted_jsonl(args.decrypted)}
    arms: list[tuple[str, Path]] = [("baseline_golddoc", args.baseline)]
    for p in args.arms:
        arms.append((p.stem, p))

    results = []
    base_correct: set[str] = set()
    for i, (name, path) in enumerate(arms):
        if not path.exists():
            results.append({"name": name, "missing": str(path)})
            continue
        rows = _load_jsonl(path)
        st = _arm_stats(name, rows, tasks)
        results.append(st)
        if i == 0:
            base_correct = set(st.get("correct_ids") or [])

    # Pairwise vs baseline
    comparisons = []
    if results and not results[0].get("missing"):
        for st in results[1:]:
            if st.get("missing"):
                continue
            cur = set(st.get("correct_ids") or [])
            comparisons.append(
                {
                    "arm": st["name"],
                    "gain": sorted(cur - base_correct),
                    "lose": sorted(base_correct - cur),
                    "n_gain": len(cur - base_correct),
                    "n_lose": len(base_correct - cur),
                    "delta_acc": float(st["accuracy"]) - float(results[0]["accuracy"]),
                    "delta_snip": (
                        None
                        if st.get("frac_answer_in_snippets") is None
                        or results[0].get("frac_answer_in_snippets") is None
                        else float(st["frac_answer_in_snippets"])
                        - float(results[0]["frac_answer_in_snippets"])
                    ),
                }
            )

    summary = {
        "arms": results,
        "vs_baseline": comparisons,
        "gate": {
            "prefer_interface_if": (
                "delta_snip > 0.05 or delta_acc > 0 on holdout; "
                "else train Sub query preference (snippet_contains_answer)"
            )
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
