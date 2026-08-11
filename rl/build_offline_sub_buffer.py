#!/usr/bin/env python3
"""Build offline Sub GRPO episode buffer from teacher runs (veRL GRPO-ready).

Each episode is one search-step decision:
  prompt  = Sub chat prefix up to (not including) the target assistant tool_call
  response = that <tool_call> search turn
  reward  = process reward on the *full* teacher search chain (or weak prefix)
  group_id = query_id  (GRPO within-question)

Strong: entity-hop query turn from gpt5/o3 (require useful retrieval).
Weak: first constraint-stack query (no hop) — lower reward for group contrast.

Example:
  python rl/build_offline_sub_buffer.py \\
    --runs data/decrypted_run_files/bm25/gpt5.jsonl data/decrypted_run_files/bm25/o3.jsonl \\
    --out data/bc/sub_offline_grpo_episodes.jsonl --train-split-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.build_filtered_multihop_sub_sft import _score_searches  # noqa: E402
from bc.convert_runs_to_multihop_sub_sft import (  # noqa: E402
    _extract_searches,
    _find_hop_index,
    _goal_multihop,
)
from bc.convert_runs_to_sub_sft import (  # noqa: E402
    _parse_args_blob,
    _parse_search_hits,
    _format_search_obs,
    load_questions,
)
from bc.splits import load_or_create_split, message_blob_has_answer  # noqa: E402
from multi_agent.schemas import SUB_SYSTEM_PROMPT_MULTIHOP  # noqa: E402
from multi_agent.search_state import empty_search_state, is_entity_query  # noqa: E402
from rl.reward import compute_episode_reward  # noqa: E402


def _tool_call_msg(query: str) -> dict[str, str]:
    return {
        "role": "assistant",
        "content": (
            f'<tool_call>{{"name":"search","arguments":{{"query":{json.dumps(query, ensure_ascii=False)}}}}}</tool_call>'
        ),
    }


def _prefix_and_target(
    *,
    query_id: str,
    question: str,
    searches: list[dict[str, Any]],
    target_idx: int,
    tool_budget: int = 6,
) -> tuple[list[dict[str, str]], str, list[str]] | None:
    """Build chat prefix before searches[target_idx] and the target query string."""
    queries: list[str] = []
    for step in searches:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or "").strip()
        if q:
            queries.append(q)
    if target_idx < 0 or target_idx >= len(queries):
        return None
    target_q = queries[target_idx]

    init_state = empty_search_state(question)
    goal = _goal_multihop(question)
    user0 = (
        f"Goal: {goal}\n"
        f"SearchState: {json.dumps(init_state, ensure_ascii=False)}\n"
        f"Context: {json.dumps({'question': question, 'query_id': query_id}, ensure_ascii=False)}\n"
        f"You may use at most {tool_budget} tool calls.\n"
        "Procedure: (1) sharp constraint queries (not the full Goal), "
        "(2) extract candidate entities from snippets into hypotheses, "
        "(3) next queries MUST include a hypothesis entity, "
        "(4) JSON report with short factual claims."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SUB_SYSTEM_PROMPT_MULTIHOP},
        {"role": "user", "content": user0},
    ]

    state = empty_search_state(question)
    state["phase"] = "explore"
    # Replay turns *before* target
    for i in range(target_idx):
        step = searches[i]
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or "").strip()
        if not q:
            continue
        hits = _parse_search_hits(step.get("output"))
        if is_entity_query(q, question):
            state["phase"] = "entity"
            q_toks = set(re.findall(r"[a-z0-9]{4,}", q.lower()))
            qn = set(re.findall(r"[a-z0-9]{4,}", question.lower()))
            for tok in sorted(q_toks - qn)[:3]:
                if tok not in {h.lower() for h in state["hypotheses"]}:
                    m = re.search(rf"\b({re.escape(tok)})\b", q, flags=re.I)
                    state["hypotheses"].append(m.group(1) if m else tok)
            state["hypotheses"] = state["hypotheses"][:5]
        messages.append(_tool_call_msg(q))
        obs = _format_search_obs(hits)
        obs = (
            obs
            + "\n\nSearchState: "
            + json.dumps(
                {
                    "phase": state["phase"],
                    "hypotheses": state["hypotheses"],
                    "unknown_constraints": state["unknown_constraints"][:4],
                },
                ensure_ascii=False,
            )
        )
        messages.append({"role": "user", "content": obs})

    return messages, target_q, queries


def _episode_from_run(
    *,
    query_id: str,
    question: str,
    answer: str,
    task: dict[str, Any],
    searches: list[dict[str, Any]],
    teacher: str,
    kind: str,
    target_idx: int,
    alphas: dict[str, float],
) -> dict[str, Any] | None:
    built = _prefix_and_target(
        query_id=query_id,
        question=question,
        searches=searches,
        target_idx=target_idx,
    )
    if not built:
        return None
    prefix, target_q, queries = built
    response_msg = _tool_call_msg(target_q)
    leak_msgs = prefix + [response_msg]
    if message_blob_has_answer(leak_msgs, answer):
        return None

    # Score: strong = full chain; weak = only prefix searches (+ target)
    if kind == "strong":
        score_searches = searches
    else:
        score_searches = searches[: target_idx + 1]
    metrics = _score_searches(
        score_searches, question=question, answer=answer, task=task
    )
    rb = compute_episode_reward(
        answer_score=0.0,
        n_search=int(metrics["n_queries"]),
        n_get_document=0,
        spawn_count=0,
        lambda_cost=float(alphas["lambda_cost"]),
        cost_norm=float(alphas["cost_norm"]),
        retrieval_hit=float(metrics["retrieval_hit"]),
        alpha_retrieval=float(alphas["alpha_retrieval"]),
        gold_doc_hit=float(metrics["gold_doc_hit"]),
        alpha_gold_doc=float(alphas["alpha_gold_doc"]),
        entity_query_frac=float(metrics["entity_query_frac"]),
        alpha_entity_query=float(alphas["alpha_entity_query"]),
        hop_occurred=float(metrics["hop_occurred"]),
        alpha_hop=float(alphas["alpha_hop"]),
        novel_query_frac=float(metrics["novel_query_frac"]),
        alpha_novel_query=float(alphas["alpha_novel_query"]),
    )
    # Weak tracks get an extra penalty so group std stays nonzero
    reward = float(rb.reward)
    if kind == "weak":
        reward -= 0.35

    return {
        "query_id": query_id,
        "group_id": query_id,
        "teacher": teacher,
        "kind": kind,
        "target_idx": target_idx,
        "target_query": target_q,
        "prompt_messages": prefix,
        "response_text": response_msg["content"],
        "reward": reward,
        "metrics": metrics,
        "n_queries_chain": len(queries),
    }


def collect_episodes(
    runs_paths: list[Path],
    questions: dict[str, dict[str, Any]],
    *,
    allowed_ids: set[str] | None,
    alphas: dict[str, float],
    max_searches_keep: int = 24,
    require_useful_strong: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for runs_path in runs_paths:
        teacher = runs_path.stem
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
                queries = []
                for step in searches:
                    args = _parse_args_blob(step.get("arguments"))
                    q = str(args.get("query") or "").strip()
                    if q:
                        queries.append(q)
                hop_i = _find_hop_index(queries, question)
                full_m = _score_searches(
                    searches, question=question, answer=answer, task=qrow
                )

                # Strong: hop turn
                if hop_i is not None:
                    useful = (
                        full_m["gold_doc_hit"] >= 0.5
                        or full_m["retrieval_hit"] >= 0.5
                    )
                    if require_useful_strong and not useful:
                        stats["skip_strong_no_retrieval"] += 1
                    else:
                        ep = _episode_from_run(
                            query_id=qid,
                            question=question,
                            answer=answer,
                            task=qrow,
                            searches=searches,
                            teacher=teacher,
                            kind="strong",
                            target_idx=hop_i,
                            alphas=alphas,
                        )
                        if ep:
                            by_qid[qid].append(ep)
                            stats["strong"] += 1
                        else:
                            stats["skip_strong_build"] += 1
                else:
                    stats["skip_no_hop"] += 1

                # Weak: first query (constraint-ish)
                ep_w = _episode_from_run(
                    query_id=qid,
                    question=question,
                    answer=answer,
                    task=qrow,
                    searches=searches,
                    teacher=teacher,
                    kind="weak",
                    target_idx=0,
                    alphas=alphas,
                )
                if ep_w:
                    by_qid[qid].append(ep_w)
                    stats["weak"] += 1
                else:
                    stats["skip_weak_build"] += 1

    # Keep groups with >=2 episodes and nonzero reward spread
    out: list[dict[str, Any]] = []
    n_groups = 0
    stds: list[float] = []
    for qid, eps in by_qid.items():
        # dedupe (teacher, kind, target_idx)
        uniq: dict[tuple, dict[str, Any]] = {}
        for e in eps:
            key = (e["teacher"], e["kind"], e["target_idx"], e["target_query"][:80])
            prev = uniq.get(key)
            if prev is None or float(e["reward"]) > float(prev["reward"]):
                uniq[key] = e
        eps2 = list(uniq.values())
        if len(eps2) < 2:
            stats["drop_small_group"] += 1
            continue
        rs = [float(e["reward"]) for e in eps2]
        mean = sum(rs) / len(rs)
        var = sum((x - mean) ** 2 for x in rs) / len(rs)
        std = var**0.5
        if std < 1e-4:
            stats["drop_zero_std"] += 1
            continue
        n_groups += 1
        stds.append(std)
        out.extend(eps2)

    stats["n_episodes"] = len(out)
    stats["n_groups"] = n_groups
    stats["mean_within_std"] = (sum(stds) / len(stds)) if stds else 0.0
    stats["unique_query_ids"] = n_groups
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
        default=ROOT / "data" / "bc" / "sub_offline_grpo_episodes.jsonl",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument("--train-split-only", action="store_true", default=True)
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--lambda-cost", type=float, default=0.05)
    ap.add_argument("--cost-norm", type=float, default=12.0)
    ap.add_argument("--alpha-retrieval", type=float, default=0.15)
    ap.add_argument("--alpha-gold-doc", type=float, default=0.40)
    ap.add_argument("--alpha-entity-query", type=float, default=0.15)
    ap.add_argument("--alpha-hop", type=float, default=0.15)
    ap.add_argument("--alpha-novel-query", type=float, default=0.10)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    questions = load_questions(args.data)
    allowed = None
    holdout: set[str] = set()
    if args.train_split_only and not args.allow_holdout:
        split = load_or_create_split(args.data, args.split)
        allowed = set(split["train_ids"])
        holdout = set(split["holdout_ids"])

    alphas = {
        "lambda_cost": args.lambda_cost,
        "cost_norm": args.cost_norm,
        "alpha_retrieval": args.alpha_retrieval,
        "alpha_gold_doc": args.alpha_gold_doc,
        "alpha_entity_query": args.alpha_entity_query,
        "alpha_hop": args.alpha_hop,
        "alpha_novel_query": args.alpha_novel_query,
    }
    episodes, stats = collect_episodes(
        list(args.runs), questions, allowed_ids=allowed, alphas=alphas
    )
    if holdout:
        leaked = [e for e in episodes if str(e["query_id"]) in holdout]
        if leaked:
            raise SystemExit(f"holdout leak: {len(leaked)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats_path = Path(str(args.out) + ".stats.json")
    payload = {"out": str(args.out), "runs": [str(p) for p in args.runs], **stats}
    stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(
        f"OFFLINE_SUB_GRPO_BUFFER_OK n={stats.get('n_episodes')} "
        f"groups={stats.get('n_groups')} mean_within_std={stats.get('mean_within_std'):.3f}"
    )


if __name__ == "__main__":
    main()
