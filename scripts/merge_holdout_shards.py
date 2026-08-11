#!/usr/bin/env python3
"""Merge sharded holdout jsonl files into one out + summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Already-done rows jsonl")
    ap.add_argument("--shards", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()

    by_qid: dict[str, dict] = {}
    for path in [args.base, *args.shards]:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                qid = str(row.get("query_id") or "")
                if qid:
                    by_qid[qid] = row

    rows = sorted(
        by_qid.values(),
        key=lambda r: (0, int(r["query_id"]))
        if str(r["query_id"]).isdigit()
        else (1, str(r["query_id"])),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    scored = [r for r in rows if r.get("error") is None]
    n_correct = sum(1 for r in scored if r.get("correct"))
    summary = {
        "out": str(args.out),
        "n_rows": len(rows),
        "n_scored": len(scored),
        "n_errors": sum(1 for r in rows if r.get("error")),
        "n_correct": n_correct,
        "accuracy": (n_correct / len(scored)) if scored else 0.0,
        "mean_reward": (
            sum(float(r.get("reward") or 0) for r in scored) / len(scored)
            if scored
            else 0.0
        ),
        "shards": [str(p) for p in args.shards],
        "base": str(args.base),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("MERGE_OK")


if __name__ == "__main__":
    main()
