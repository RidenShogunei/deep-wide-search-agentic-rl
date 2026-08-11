#!/usr/bin/env python3
"""Gold-doc search-step Sub SFT from teacher runs.

Hard filter: chain must hit at least one gold docid. Prefer true hop
(explore → entity → later search hits gold). Emit step-expanded rows so
training upsamples gold-hitting search turns and can drop misses.

Example:
  python bc/build_golddoc_sub_sft.py --train-split-only \\
    --out data/bc/sub_sft_golddoc_steps.jsonl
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

from bc.build_filtered_multihop_sub_sft import _score_searches  # noqa: E402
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
from multi_agent.search_state import is_entity_query  # noqa: E402
from rl.reward import gold_doc_ids_from_task  # noqa: E402


def _run_source_tag(path: Path) -> str:
    return path.stem


def _step_gold_flags(
    searches: list[dict[str, Any]], gdocs: set[str]
) -> list[bool]:
    flags: list[bool] = []
    for step in searches:
        hits = _parse_search_hits(step.get("output"))
        docids = {
            str(h["docid"])
            for h in hits
            if h.get("docid") and h["docid"] != "unknown"
        }
        flags.append(bool(gdocs and (gdocs & docids)))
    return flags


def _true_hop_to_gold(
    searches: list[dict[str, Any]], question: str, step_hits: list[bool]
) -> bool:
    """Explore (non-entity) then entity query, with gold hit at/after that hop."""
    queries: list[str] = []
    for step in searches:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or args.get("q") or "").strip()
        queries.append(q)
    if len(queries) < 2:
        return False
    seen_explore = False
    hop_i: int | None = None
    for i, q in enumerate(queries):
        ent = is_entity_query(q, question) if q else False
        if not ent:
            seen_explore = True
        elif seen_explore and ent:
            hop_i = i
            break
    if hop_i is None:
        return False
    return any(step_hits[j] for j in range(hop_i, len(step_hits)))


def _expand_demo_steps(
    demo: dict[str, Any],
    *,
    step_hits: list[bool],
    drop_miss_steps: bool,
    upsample_hit: int,
    upsample_true_hop: int,
    true_hop: bool,
) -> list[dict[str, Any]]:
    """One supervised row per assistant turn; upsample gold-hit searches."""
    msgs = list(demo.get("messages") or [])
    search_asst_idxs: list[int] = []
    report_idx: int | None = None
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        content = str(m.get("content") or "")
        if "<tool_call>" in content and "search" in content:
            search_asst_idxs.append(i)
        else:
            report_idx = i

    # Align flags to windowed searches inside the demo (same order as tool_calls).
    n_search = len(search_asst_idxs)
    flags = list(step_hits[:n_search])
    if len(flags) < n_search:
        flags = flags + ([False] * (n_search - len(flags)))

    out: list[dict[str, Any]] = []
    hit_reps = max(1, int(upsample_hit))
    if true_hop:
        hit_reps = max(hit_reps, int(upsample_true_hop))

    for si, asst_i in enumerate(search_asst_idxs):
        hit = bool(flags[si]) if si < len(flags) else False
        if not hit and drop_miss_steps:
            continue
        tag = "golddoc_step_hit" if hit else "golddoc_step_miss"
        reps = hit_reps if hit else 1
        row_base = {
            **{k: v for k, v in demo.items() if k != "messages"},
            "messages": msgs[: asst_i + 1],
            "tag": tag,
            "step_gold_hit": hit,
            "step_index": si,
            "true_hop_to_gold": true_hop,
        }
        for r in range(reps):
            row = dict(row_base)
            if r > 0:
                row["upsample_idx"] = r
            out.append(row)

    if report_idx is not None:
        out.append(
            {
                **{k: v for k, v in demo.items() if k != "messages"},
                "messages": msgs[: report_idx + 1],
                "tag": "golddoc_report",
                "step_gold_hit": True,
                "step_index": -1,
                "true_hop_to_gold": true_hop,
            }
        )
    return out


def _window_searches(
    searches: list[dict[str, Any]],
    question: str,
    tool_budget: int,
) -> list[dict[str, Any]]:
    """Match ``chain_to_multihop_demo`` window selection."""
    from bc.convert_runs_to_multihop_sub_sft import _find_hop_index

    queries: list[str] = []
    for step in searches:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or "").strip()
        if q:
            queries.append(q)
    hop_i = _find_hop_index(queries, question)
    if hop_i is not None:
        start = max(0, hop_i - 2)
        end = min(len(searches), start + tool_budget)
        if hop_i >= end:
            end = min(len(searches), hop_i + 1)
            start = max(0, end - tool_budget)
        return searches[start:end]
    return searches[:tool_budget]


def collect_golddoc_demos(
    runs_paths: list[Path],
    questions: dict[str, dict[str, Any]],
    *,
    allowed_ids: set[str] | None,
    tool_budget: int = 6,
    drop_answer_leak: bool = True,
    max_searches_keep: int = 24,
    drop_miss_steps: bool = True,
    upsample_hit: int = 3,
    upsample_true_hop: int = 3,
    keep_non_hop: bool = True,
    non_hop_weight: float = 0.35,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    chain_candidates: list[dict[str, Any]] = []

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
                if metrics["gold_doc_hit"] < 0.5:
                    stats["skip_no_gdoc"] += 1
                    continue

                gdocs = gold_doc_ids_from_task(qrow)
                step_hits = _step_gold_flags(searches, gdocs)
                if not any(step_hits):
                    stats["skip_no_step_gdoc"] += 1
                    continue

                demo = chain_to_multihop_demo(
                    query_id=qid,
                    question=question,
                    searches=searches,
                    tool_budget=tool_budget,
                    require_hop=False,
                )
                if not demo:
                    stats["skip_demo_build"] += 1
                    continue
                if drop_answer_leak and message_blob_has_answer(
                    demo["messages"], answer
                ):
                    stats["skip_leak"] += 1
                    continue

                window = _window_searches(searches, question, tool_budget)
                window_hits = _step_gold_flags(window, gdocs)
                if not any(window_hits):
                    # Full chain hits gold outside the BC window — skip.
                    stats["skip_window_no_gdoc"] += 1
                    continue
                true_hop = _true_hop_to_gold(window, question, window_hits)
                if not true_hop and not keep_non_hop:
                    stats["skip_non_hop"] += 1
                    continue

                # Score: gold already required; boost true hop.
                score = (
                    1.0
                    + (0.5 if true_hop else 0.0)
                    + 0.1 * float(metrics.get("entity_query_frac") or 0)
                )
                if not true_hop:
                    score *= float(non_hop_weight)

                demo["tag"] = "golddoc_sub"
                demo["source"] = f"browsecomp_plus_runs_golddoc:{src}"
                demo["teacher"] = src
                demo["filter_metrics"] = metrics
                demo["filter_score"] = score
                demo["step_gold_hits"] = window_hits
                demo["true_hop_to_gold"] = true_hop
                chain_candidates.append(demo)
                stats["kept_chains"] += 1
                if true_hop:
                    stats["kept_true_hop"] += 1

    best: dict[tuple[str, str], dict[str, Any]] = {}
    for d in chain_candidates:
        key = (str(d["query_id"]), str(d.get("teacher") or ""))
        prev = best.get(key)
        if prev is None or float(d["filter_score"]) > float(prev["filter_score"]):
            best[key] = d
    deduped = list(best.values())
    stats["after_dedupe"] = len(deduped)

    out: list[dict[str, Any]] = []
    for d in sorted(
        deduped, key=lambda x: (-float(x["filter_score"]), str(x["query_id"]))
    ):
        expanded = _expand_demo_steps(
            d,
            step_hits=list(d.get("step_gold_hits") or []),
            drop_miss_steps=drop_miss_steps,
            upsample_hit=upsample_hit,
            upsample_true_hop=upsample_true_hop,
            true_hop=bool(d.get("true_hop_to_gold")),
        )
        out.extend(expanded)
        stats["expanded_rows"] += len(expanded)

    stats["n_demos"] = len(out)
    stats["unique_query_ids"] = len({str(d["query_id"]) for d in deduped})
    stats["frac_true_hop"] = (
        sum(1 for d in deduped if d.get("true_hop_to_gold")) / max(1, len(deduped))
    )
    stats["n_step_hit"] = sum(1 for r in out if r.get("tag") == "golddoc_step_hit")
    stats["n_step_miss"] = sum(1 for r in out if r.get("tag") == "golddoc_step_miss")
    stats["n_report"] = sum(1 for r in out if r.get("tag") == "golddoc_report")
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
        default=ROOT / "data" / "bc" / "sub_sft_golddoc_steps.jsonl",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument("--train-split-only", action="store_true", default=True)
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--tool-budget", type=int, default=6)
    ap.add_argument("--drop-miss-steps", action="store_true", default=True)
    ap.add_argument("--keep-miss-steps", action="store_true")
    ap.add_argument("--upsample-hit", type=int, default=3)
    ap.add_argument("--upsample-true-hop", type=int, default=3)
    ap.add_argument("--drop-non-hop", action="store_true")
    ap.add_argument("--non-hop-weight", type=float, default=0.35)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    questions = load_questions(args.data)
    allowed = None
    holdout: set[str] = set()
    if args.train_split_only and not args.allow_holdout:
        split = load_or_create_split(args.data, args.split)
        allowed = set(split["train_ids"])
        holdout = set(split["holdout_ids"])

    demos, stats = collect_golddoc_demos(
        list(args.runs),
        questions,
        allowed_ids=allowed,
        tool_budget=args.tool_budget,
        drop_miss_steps=args.drop_miss_steps and not args.keep_miss_steps,
        upsample_hit=args.upsample_hit,
        upsample_true_hop=args.upsample_true_hop,
        keep_non_hop=not args.drop_non_hop,
        non_hop_weight=args.non_hop_weight,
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
        f"GOLDDOC_SFT_OK demos={stats.get('n_demos')} "
        f"unique_q={stats.get('unique_query_ids')} "
        f"true_hop={stats.get('frac_true_hop'):.2f} "
        f"step_hit={stats.get('n_step_hit')}"
    )


if __name__ == "__main__":
    main()
