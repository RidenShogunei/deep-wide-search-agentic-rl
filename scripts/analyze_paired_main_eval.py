#!/usr/bin/env python3
"""Paired analysis: fixed gold vs live Sub vs live-report replay.

Usage:
  python scripts/analyze_paired_main_eval.py \\
    --live-em outputs/eval_main_only_em_live_holdout.jsonl \\
    --live-bc outputs/eval_golddoc_holdout.jsonl \\
    --fixed-em outputs/eval_main_only_em_fixed_holdout.jsonl \\
    --fixed-bc outputs/eval_bc_main_fixed_holdout.jsonl \\
    --replay-em outputs/eval_main_only_em_replay_holdout.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rows(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            out[str(rec.get("query_id"))] = rec
    return out


def acc(rows: dict[str, dict[str, Any]], ids: set[str] | None = None) -> tuple[int, int, float]:
    keys = list(ids) if ids is not None else list(rows)
    keys = [k for k in keys if k in rows]
    n = len(keys)
    c = sum(1 for k in keys if rows[k].get("correct"))
    return c, n, (c / n if n else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-em", type=Path, required=True)
    ap.add_argument("--live-bc", type=Path, default=None)
    ap.add_argument("--fixed-em", type=Path, default=None)
    ap.add_argument("--fixed-bc", type=Path, default=None)
    ap.add_argument("--replay-em", type=Path, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/paired_main_eval_summary.json"),
    )
    args = ap.parse_args()

    live_em = load_rows(args.live_em)
    live_bc = load_rows(args.live_bc)
    fixed_em = load_rows(args.fixed_em)
    fixed_bc = load_rows(args.fixed_bc)
    replay_em = load_rows(args.replay_em)

    all_live = set(live_em) & (set(live_bc) if live_bc else set(live_em))
    fixed_ids = set(fixed_em) & (set(fixed_bc) if fixed_bc else set(fixed_em))
    # Prefer overlap of all available arms for clean pairing
    core = set(live_em)
    for s in (live_bc, fixed_em, fixed_bc, replay_em):
        if s:
            core &= set(s)

    summary: dict[str, Any] = {
        "n_live_em": len(live_em),
        "n_live_bc": len(live_bc),
        "n_fixed_em": len(fixed_em),
        "n_fixed_bc": len(fixed_bc),
        "n_replay_em": len(replay_em),
        "n_core_overlap": len(core),
    }

    def arm(name: str, rows: dict[str, dict[str, Any]], ids: set[str]) -> dict[str, Any]:
        c, n, a = acc(rows, ids)
        return {"name": name, "correct": c, "n": n, "accuracy": a}

    summary["on_all_live_em"] = arm("live_em", live_em, set(live_em))
    if live_bc:
        summary["on_live_paired"] = {
            "live_em": arm("live_em", live_em, all_live),
            "live_bc": arm("live_bc", live_bc, all_live),
        }
    if fixed_em:
        ids = fixed_ids if fixed_bc else set(fixed_em)
        summary["on_fixed_paired"] = {
            "fixed_em": arm("fixed_em", fixed_em, ids),
            **({"fixed_bc": arm("fixed_bc", fixed_bc, ids)} if fixed_bc else {}),
        }
    if core:
        summary["on_core_overlap"] = {
            k: arm(k, rows, core)
            for k, rows in [
                ("live_em", live_em),
                ("live_bc", live_bc),
                ("fixed_em", fixed_em),
                ("fixed_bc", fixed_bc),
                ("replay_em", replay_em),
            ]
            if rows
        }
        # Contingency: fixed correct but live wrong → evidence gap / scheduling
        if fixed_em and live_em:
            fg = [
                q
                for q in core
                if fixed_em.get(q, {}).get("correct") and not live_em.get(q, {}).get("correct")
            ]
            lg = [
                q
                for q in core
                if live_em.get(q, {}).get("correct") and not fixed_em.get(q, {}).get("correct")
            ]
            summary["fixed_ok_live_fail"] = len(fg)
            summary["live_ok_fixed_fail"] = len(lg)
        if replay_em and fixed_em and live_em:
            # If replay (live reports, ANSWER-only) ≈ live → scheduling not main gap
            # If replay ≈ fixed >> live → scheduling/SPAWN hurts
            # If replay ≈ live << fixed → Sub report quality is the gap
            summary["interpretation_hints"] = {
                "report_quality_gap": (
                    "if fixed_em >> replay_em ≈ live_em → Sub report quality dominates"
                ),
                "scheduling_gap": (
                    "if fixed_em ≈ replay_em >> live_em → SPAWN/multi-turn scheduling dominates"
                ),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
