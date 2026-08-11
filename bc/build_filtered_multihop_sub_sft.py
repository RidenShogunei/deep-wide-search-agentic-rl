#!/usr/bin/env python3
"""Reward-filtered multi-hop Sub SFT from official teacher runs (offline / filtered BC).

Scores each teacher search chain with gold_doc_hit / retrieval_hit / hop, keeps
only train-split demos that show a hop AND retrieve something useful, then writes
BC-ready messages (same schema as ``convert_runs_to_multihop_sub_sft``).

Example:
  python bc/build_filtered_multihop_sub_sft.py \\
    --runs data/decrypted_run_files/bm25/gpt5.jsonl \\
           data/decrypted_run_files/bm25/o3.jsonl \\
    --out data/bc/sub_sft_multihop_filtered.jsonl \\
    --train-split-only --require-useful-retrieval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.convert_runs_to_multihop_sub_sft import (  # noqa: E402
    _extract_searches,
    chain_to_multihop_demo,
)
from bc.convert_runs_to_sub_sft import (  # noqa: E402
    _parse_args_blob,
    _parse_search_hits,
    load_questions,
)
from bc.splits import load_or_create_split, message_blob_has_answer  # noqa: E402
from multi_agent.search_state import is_entity_query, novel_token_fraction  # noqa: E402
from rl.reward import gold_doc_ids_from_task, gold_in_retrieval_text  # noqa: E402


def _score_searches(
    searches: list[dict[str, Any]],
    *,
    question: str,
    answer: str,
    task: dict[str, Any],
) -> dict[str, Any]:
    queries: list[str] = []
    docids: set[str] = set()
    texts: list[str] = []
    for step in searches:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or args.get("q") or "").strip()
        if q:
            queries.append(q)
        hits = _parse_search_hits(step.get("output"))
        for h in hits:
            if h.get("docid") and h["docid"] != "unknown":
                docids.add(str(h["docid"]))
            snip = str(h.get("snippet") or "")
            if snip:
                texts.append(snip)

    gdocs = gold_doc_ids_from_task(task)
    gold_doc_hit = 1.0 if (gdocs and (gdocs & docids)) else 0.0
    retrieval_hit = 1.0 if gold_in_retrieval_text(answer, texts) else 0.0

    entity_flags = [is_entity_query(q, question) for q in queries]
    novel_fracs = [novel_token_fraction(q, question) for q in queries]
    entity_frac = (
        float(sum(entity_flags)) / len(entity_flags) if entity_flags else 0.0
    )
    novel_frac = (
        float(sum(novel_fracs)) / len(novel_fracs) if novel_fracs else 0.0
    )

    hop = 0.0
    if len(entity_flags) >= 2:
        seen_explore = False
        for flag in entity_flags:
            if not flag:
                seen_explore = True
            elif seen_explore and flag:
                hop = 1.0
                break

    # Prefer gold-doc retrieval; answer-in-snippet next; hop/entity as tie-breakers.
    score = (
        1.00 * gold_doc_hit
        + 0.50 * retrieval_hit
        + 0.25 * hop
        + 0.10 * entity_frac
        + 0.05 * novel_frac
    )
    return {
        "gold_doc_hit": gold_doc_hit,
        "retrieval_hit": retrieval_hit,
        "hop_occurred": hop,
        "entity_query_frac": entity_frac,
        "novel_query_frac": novel_frac,
        "n_queries": len(queries),
        "n_gold_overlap": len(gdocs & docids),
        "filter_score": score,
    }


def _run_source_tag(path: Path) -> str:
    return path.stem  # gpt5 / o3


def collect_filtered_demos(
    runs_paths: list[Path],
    questions: dict[str, dict[str, Any]],
    *,
    allowed_ids: set[str] | None,
    tool_budget: int = 6,
    require_hop: bool = True,
    require_useful_retrieval: bool = True,
    min_score: float = 0.0,
    drop_answer_leak: bool = True,
    max_searches_keep: int = 24,
    upsample_gold_doc: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []

    for runs_path in runs_paths:
        src = _run_source_tag(runs_path)
        with runs_path.open("r", encoding="utf-8") as f:
            for line in f:
                stats["rows"] += 1
                row = json.loads(line)
                if row.get("status") not in {None, "completed"}:
                    stats["skip_status"] += 1
                    continue
                qid = str(row.get("query_id"))
                if allowed_ids is not None and qid not in allowed_ids:
                    stats["skip_split"] += 1
                    continue
                qrow = questions.get(qid) or {}
                question = str(qrow.get("query") or qrow.get("question") or "")
                answer = str(qrow.get("answer") or "")
                if not question:
                    stats["skip_no_q"] += 1
                    continue
                searches = _extract_searches(row.get("result") or [])[
                    :max_searches_keep
                ]
                if len(searches) < 2:
                    stats["skip_short"] += 1
                    continue

                metrics = _score_searches(
                    searches, question=question, answer=answer, task=qrow
                )
                if require_hop and metrics["hop_occurred"] < 0.5:
                    stats["skip_no_hop"] += 1
                    continue
                useful = (
                    metrics["gold_doc_hit"] >= 0.5
                    or metrics["retrieval_hit"] >= 0.5
                )
                if require_useful_retrieval and not useful:
                    stats["skip_no_retrieval"] += 1
                    continue
                if float(metrics["filter_score"]) < float(min_score):
                    stats["skip_min_score"] += 1
                    continue

                demo = chain_to_multihop_demo(
                    query_id=qid,
                    question=question,
                    searches=searches,
                    tool_budget=tool_budget,
                    require_hop=require_hop,
                )
                if not demo:
                    stats["skip_demo_build"] += 1
                    continue
                if drop_answer_leak and message_blob_has_answer(
                    demo["messages"], answer
                ):
                    stats["skip_leak"] += 1
                    continue

                demo["tag"] = "multihop_sub_filtered"
                demo["source"] = f"browsecomp_plus_runs_multihop:{src}"
                demo["teacher"] = src
                demo["filter_metrics"] = metrics
                demo["filter_score"] = metrics["filter_score"]
                candidates.append(demo)
                stats["kept_raw"] += 1

    # Dedupe: same (query_id, teacher) keep highest score; then optionally
    # keep both teachers for the same query_id (diverse search styles).
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for d in candidates:
        key = (str(d["query_id"]), str(d.get("teacher") or ""))
        prev = best.get(key)
        if prev is None or float(d["filter_score"]) > float(prev["filter_score"]):
            best[key] = d
    deduped = list(best.values())
    stats["after_dedupe"] = len(deduped)

    # Crude reward-weighted BC: upsample gold-doc hits.
    out: list[dict[str, Any]] = []
    for d in sorted(
        deduped, key=lambda x: (-float(x["filter_score"]), str(x["query_id"]))
    ):
        reps = 1
        gdoc = float((d.get("filter_metrics") or {}).get("gold_doc_hit") or 0)
        if gdoc >= 0.5 and upsample_gold_doc > 1:
            reps = int(upsample_gold_doc)
            stats["upsampled_gdoc"] += reps - 1
        for i in range(reps):
            row = dict(d)
            if i > 0:
                row["upsample_idx"] = i
            out.append(row)
    stats["n_demos"] = len(out)
    stats["unique_query_ids"] = len({str(d["query_id"]) for d in deduped})
    stats["frac_gdoc"] = (
        sum(
            1
            for d in deduped
            if float((d.get("filter_metrics") or {}).get("gold_doc_hit") or 0) >= 0.5
        )
        / max(1, len(deduped))
    )
    stats["frac_rhit"] = (
        sum(
            1
            for d in deduped
            if float((d.get("filter_metrics") or {}).get("retrieval_hit") or 0) >= 0.5
        )
        / max(1, len(deduped))
    )
    stats["mean_score"] = (
        sum(float(d["filter_score"]) for d in deduped) / max(1, len(deduped))
    )
    return out, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=[
            ROOT / "data" / "decrypted_run_files" / "bm25" / "gpt5.jsonl",
            ROOT / "data" / "decrypted_run_files" / "bm25" / "o3.jsonl",
        ],
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "sub_sft_multihop_filtered.jsonl",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument("--train-split-only", action="store_true", default=True)
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--tool-budget", type=int, default=6)
    ap.add_argument("--allow-no-hop", action="store_true")
    ap.add_argument(
        "--require-useful-retrieval",
        action="store_true",
        default=True,
        help="Keep only chains with gold_doc_hit or answer-in-snippet",
    )
    ap.add_argument(
        "--allow-no-retrieval",
        action="store_true",
        help="Disable useful-retrieval filter",
    )
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument(
        "--upsample-gold-doc",
        type=int,
        default=2,
        help="Repeat demos with gold_doc_hit this many times (weighted BC)",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON stats path (default: <out>.stats.json)",
    )
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    questions = load_questions(args.data)
    allowed = None
    if args.train_split_only and not args.allow_holdout:
        split = load_or_create_split(args.data, args.split)
        allowed = set(split["train_ids"])
        # Hard refuse holdout leakage into out file later
        holdout = set(split["holdout_ids"])
    else:
        holdout = set()

    demos, stats = collect_filtered_demos(
        list(args.runs),
        questions,
        allowed_ids=allowed,
        tool_budget=args.tool_budget,
        require_hop=not args.allow_no_hop,
        require_useful_retrieval=args.require_useful_retrieval
        and not args.allow_no_retrieval,
        min_score=args.min_score,
        upsample_gold_doc=args.upsample_gold_doc,
    )

    if holdout:
        leaked = [d for d in demos if str(d["query_id"]) in holdout]
        if leaked:
            raise SystemExit(
                f"Refusing to write: {len(leaked)} demos intersect holdout"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d in demos:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    stats_path = args.stats_out or Path(str(args.out) + ".stats.json")
    payload = {
        "out": str(args.out),
        "runs": [str(p) for p in args.runs],
        "n_train_ids": len(allowed) if allowed is not None else None,
        **stats,
    }
    stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(
        f"FILTERED_MULTIHOP_SFT_OK demos={stats.get('n_demos')} "
        f"unique_q={stats.get('unique_query_ids')} "
        f"frac_gdoc={stats.get('frac_gdoc'):.2f} "
        f"mean_score={stats.get('mean_score'):.2f}"
    )


if __name__ == "__main__":
    main()
