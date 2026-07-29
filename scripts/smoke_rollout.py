#!/usr/bin/env python3
"""Env-only smoke: load BrowseComp-Plus task, call search/get_document, evaluate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.adapter import BrowseCompPlusEnvAdapter
from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl")
    ap.add_argument("--index", type=Path, default=ROOT / "indexes" / "bm25")
    ap.add_argument(
        "--browsecomp-plus-root",
        type=Path,
        default=ROOT / "third_party" / "BrowseComp-Plus",
    )
    ap.add_argument("--query-id", type=str, default=None)
    ap.add_argument("--trajectory-dir", type=Path, default=ROOT / "trajectories")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(f"Missing dataset: {args.data}. Run bash scripts/setup_data.sh first.")
    if not args.index.exists():
        raise SystemExit(f"Missing BM25 index: {args.index}. Run bash scripts/setup_data.sh first.")

    tasks = load_decrypted_jsonl(args.data)
    task = tasks[0]
    if args.query_id:
        task = next(t for t in tasks if t["query_id"] == args.query_id)

    tools = BrowseCompPlusTools.from_bm25(
        index_path=args.index,
        browsecomp_plus_root=args.browsecomp_plus_root,
        k=5,
    )
    env = BrowseCompPlusEnvAdapter(
        tools=tools,
        evaluator=BrowseCompPlusEvaluator(mode="exact_match"),
        trajectory_dir=args.trajectory_dir,
    )
    obs = env.reset(task)
    print("=== Prompt preview ===")
    print(obs["prompt"][:400], "...\n")

    # Deterministic tool-use smoke (not LLM): search with the question, then answer
    search_out = env.step("search", {"query": task["question"][:200]})
    print("=== search ===")
    print(search_out["content"][:600], "...\n")

    docids = (search_out.get("metadata") or {}).get("results") or []
    if docids:
        docid = docids[0]["docid"]
        browse_out = env.step("get_document", {"docid": docid})
        print("=== get_document ===")
        print(browse_out["content"][:600], "...\n")

    # Dummy response using gold (sanity that evaluator path works); real train uses model
    response = (
        f"Explanation: Smoke test using retrieved evidence.\n"
        f"Exact Answer: {task['answer']}\n"
        f"Confidence: 50%"
    )
    ev = env.evaluate(response)
    path = env.save_trajectory(response)
    print("=== evaluate ===")
    print(json.dumps({
        "reward": ev.reward,
        "is_correct": ev.is_correct,
        "extracted": ev.extracted_answer,
        "gold": ev.gold_answer,
        "trajectory": str(path),
        "n_search": env.cost.n_search,
        "n_get_document": env.cost.n_get_document,
    }, ensure_ascii=False, indent=2))

    assert env.cost.n_search >= 1, "search tool was not called"
    assert ev.reward == 1.0, "expected reward 1.0 for gold answer smoke"
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
