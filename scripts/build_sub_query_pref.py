#!/usr/bin/env python3
"""Build Sub search-query preference pairs (snippet_contains_answer).

Protocol (Phase 8.2):
  - Freeze BC Main + existing Sub weights for labeling
  - Fix snip2048 retrieval interface
  - Same SPAWN subgoal → sample K first-step search queries from Sub
  - Label by whether returned snippets contain the answer string
  - Preference messages end at the search <tool_call> only (no report)

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/build_sub_query_pref.py \\
    --config configs/eval_iface_snip2048_holdout.yaml \\
    --limit 8 --group-size 6 --shard 0/1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_loop.browsecomp_plus_loop import parse_tool_calls
from bc.splits import load_or_create_split
from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.main_agent import MainAgent
from multi_agent.schemas import ActionSpawn, parse_main_action, sub_system_prompt
from multi_agent.search_state import empty_search_state, enforce_query_policy
from rl.spawn_pref_metrics import evidence_score


def _resolve_model(cfg: dict[str, Any]) -> str:
    p = cfg.get("model_path")
    if p and Path(p).exists():
        return str(p)
    # Prefer local snapshot used by prior DPO runs.
    snap = Path(
        "/home/jinxu/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/"
        "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    if snap.exists():
        return str(snap)
    return str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))


def _obs(question: str, budget: int = 8) -> dict[str, Any]:
    return {
        "question": question,
        "state": {"phase": "init", "spawned": 0},
        "search_state": empty_search_state(question),
        "reports": [],
        "budget": budget,
    }


def _sample_spawn(main: MainAgent, obs: dict[str, Any]) -> ActionSpawn | None:
    last_gen: dict[str, Any] | None = None
    for _ in range(4):
        action, last_gen = main.act(obs)
        if isinstance(action, ActionSpawn) and action.jobs:
            return action
    action = parse_main_action((last_gen or {}).get("text") or "")
    if isinstance(action, ActionSpawn) and action.jobs:
        return action
    return None


def _sub_prompt_messages(
    *,
    goal: str,
    question: str,
    tool_budget: int,
    multihop: bool,
) -> list[dict[str, str]]:
    ss = empty_search_state(question)
    context = {"question": question}
    if multihop:
        user = (
            f"Goal: {goal}\n"
            f"SearchState: {json.dumps(ss, ensure_ascii=False)}\n"
            f"Context: {json.dumps(context, ensure_ascii=False)}\n"
            f"You may use at most {tool_budget} tool calls.\n"
            "Procedure: constraint queries → extract entities into hypotheses → "
            "entity queries MUST include a hypothesis → JSON report.\n"
            "First action MUST be a search <tool_call> (do not report yet)."
        )
    else:
        user = (
            f"Goal: {goal}\n"
            f"Context: {json.dumps(context, ensure_ascii=False)}\n"
            f"You may use at most {tool_budget} tool calls. "
            "Rewrite the Goal into keyword search queries (do not paste the Goal as the query). "
            "First action MUST be a search <tool_call>."
        )
    system = sub_system_prompt(multihop=multihop, include_get_document=False)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _tool_call_assistant(query: str) -> str:
    return (
        "<tool_call>"
        + json.dumps(
            {"name": "search", "arguments": {"query": query}},
            ensure_ascii=False,
        )
        + "</tool_call>"
    )


def _extract_search_query(text: str, goal: str) -> str | None:
    calls = parse_tool_calls(text or "")
    for c in calls:
        if (c.get("name") or "") == "search":
            q = str((c.get("arguments") or {}).get("query") or "").strip()
            if q:
                return q[:300]
    # fallback: no parseable tool call
    q = re.sub(
        r"^(gather evidence to help answer:\s*|find\s+|identify\s+|investigate\s+)",
        "",
        goal,
        flags=re.I,
    ).strip()
    return (q or goal)[:180] if goal else None


def _score_query(
    *,
    tools: BrowseCompPlusTools,
    query: str,
    gold: str,
    task: dict[str, Any],
) -> dict[str, Any]:
    result = tools.search(query)
    tc = {
        "name": "search",
        "args": {"query": query},
        "result_summary": (result.content or "")[:500],
        "metadata": result.metadata,
    }
    m = evidence_score(gold=gold, tool_calls=[tc], report=None, task=task)
    # evidence_score already uses snippets/passages from metadata
    m["query"] = query
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eval_iface_snip2048_holdout.yaml",
    )
    ap.add_argument("--split", type=Path, default=ROOT / "data" / "bc" / "split_ids.json")
    ap.add_argument("--main-adapter", type=Path, default=ROOT / "checkpoints" / "bc_main")
    ap.add_argument("--sub-adapter", type=Path, default=ROOT / "checkpoints" / "bc_sub_golddoc")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "bc" / "sub_query_pref.jsonl")
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs" / "sub_query_pref_summary.json",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--sub-temperature", type=float, default=0.8)
    ap.add_argument("--main-temperature", type=float, default=0.0)
    ap.add_argument("--tool-budget", type=int, default=4)
    ap.add_argument("--shard", type=str, default="", help="k/n of train tasks")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--require-snip-diff",
        action="store_true",
        default=True,
    )
    ap.add_argument("--no-require-snip-diff", action="store_false", dest="require_snip_diff")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    split = load_or_create_split(args.split)
    train_ids = [str(x) for x in split["train_ids"]]
    tasks_by_id = {
        str(t.get("query_id")): t
        for t in load_decrypted_jsonl(ROOT / cfg["decrypted_jsonl"])
    }
    tasks = [tasks_by_id[i] for i in train_ids if i in tasks_by_id]
    if args.limit:
        tasks = tasks[: args.limit]
    if args.shard:
        k_s, n_s = args.shard.split("/", 1)
        k, n = int(k_s), int(n_s)
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
        print(f"[sub_query_pref] shard={k}/{n} tasks={len(tasks)}")

    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    done.add(str(json.loads(line).get("query_id")))
                except Exception:
                    continue
        print(f"[sub_query_pref] resume skip={len(done)}")

    pending = [t for t in tasks if str(t.get("query_id")) not in done]
    model_path = _resolve_model(cfg)
    print(f"[sub_query_pref] model={model_path} pending={len(pending)}")

    dual = DualLoRAModel(
        model_path=model_path,
        device=cfg.get("device", "cuda:0"),
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    dual.load_adapter("main", args.main_adapter)
    dual.load_adapter("sub", args.sub_adapter)

    tools = BrowseCompPlusTools.from_bm25(
        index_path=ROOT / cfg["index_path"],
        browsecomp_plus_root=ROOT
        / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 2048)),
        include_get_document=False,
        auto_append_documents=0,
        doc_max_tokens=int(cfg.get("doc_max_tokens", 2048)),
        passage_window=str(cfg.get("passage_window", "head")),
    )
    print(
        f"[sub_query_pref] tools snippet={tools.snippet_max_tokens} "
        f"(fixed snip2048 protocol)"
    )

    def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
        return dual.generate(
            role, messages, max_new_tokens=max_new_tokens, temperature=temperature
        )

    main = MainAgent(
        generate_fn=generate_fn,
        max_new_tokens=int(cfg.get("main_max_new_tokens", 512)),
        temperature=float(args.main_temperature),
    )
    multihop = bool(cfg.get("multihop_search", True))
    enforce_guards = bool(cfg.get("enforce_query_guards", True))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and args.out.exists() else "w"
    pairs_this = 0
    n_skip = 0
    t0 = time.time()

    with args.out.open(mode, encoding="utf-8") as fout:
        for i, task in enumerate(pending, 1):
            qid = str(task.get("query_id"))
            question = str(task.get("question") or task.get("query") or "")
            gold = str(task.get("answer") or task.get("gold_answer") or "")
            t_ep = time.time()

            spawn = _sample_spawn(main, _obs(question))
            if not spawn or not spawn.jobs:
                n_skip += 1
                continue
            goal = str(spawn.jobs[0].goal)
            budget = max(
                1,
                min(int(str(spawn.jobs[0].budget or args.tool_budget)), args.tool_budget),
            )
            prompt_msgs = _sub_prompt_messages(
                goal=goal,
                question=question,
                tool_budget=budget,
                multihop=multihop,
            )

            samples: list[dict[str, Any]] = []
            seen_q: set[str] = set()
            ss0 = empty_search_state(question)

            def _add_query_sample(
                *,
                msgs_prefix: list[dict[str, Any]],
                q: str,
                hop: int,
            ) -> None:
                q_key = q.strip().lower()
                if not q_key or q_key in seen_q:
                    return
                seen_q.add(q_key)
                metrics = _score_query(tools=tools, query=q, gold=gold, task=task)
                assistant = _tool_call_assistant(q)
                samples.append(
                    {
                        "query": q,
                        "hop": hop,
                        "metrics": metrics,
                        "messages": list(msgs_prefix)
                        + [{"role": "assistant", "content": assistant}],
                    }
                )

            # Hop-1: sample diverse first search queries
            tries = max(args.group_size * 2, args.group_size)
            for _ in range(tries):
                if len(samples) >= args.group_size:
                    break
                gen = generate_fn(
                    "sub",
                    prompt_msgs,
                    max_new_tokens=min(192, int(cfg.get("sub_max_new_tokens", 512))),
                    temperature=float(args.sub_temperature),
                )
                text = (gen.get("text") or "").strip()
                raw_q = _extract_search_query(text, goal)
                if not raw_q:
                    continue
                q = raw_q
                if enforce_guards:
                    q2, _note = enforce_query_policy(
                        raw_q, goal=goal, question=question, search_state=ss0
                    )
                    if q2:
                        q = q2
                _add_query_sample(msgs_prefix=prompt_msgs, q=q, hop=1)

            # If no snip+/- yet, sample hop-2 queries after observing hop-1 search
            has_pos = any(s["metrics"].get("answer_in_snippets") for s in samples)
            has_neg = any(not s["metrics"].get("answer_in_snippets") for s in samples)
            if samples and not (has_pos and has_neg):
                for base in list(samples)[: min(2, len(samples))]:
                    q1 = base["query"]
                    res1 = tools.search(q1)
                    obs = (
                        f"[tool:search] {(res1.content or '')[:800]}\n\n"
                        "Issue another search <tool_call> with a different keyword query "
                        "to find the answer span. Do not report yet."
                    )
                    msgs2 = list(base["messages"]) + [{"role": "user", "content": obs}]
                    gen = generate_fn(
                        "sub",
                        msgs2,
                        max_new_tokens=min(192, int(cfg.get("sub_max_new_tokens", 512))),
                        temperature=float(args.sub_temperature),
                    )
                    raw_q = _extract_search_query((gen.get("text") or "").strip(), goal)
                    if not raw_q:
                        continue
                    q = raw_q
                    if enforce_guards:
                        q2, _note = enforce_query_policy(
                            raw_q, goal=goal, question=question, search_state=ss0
                        )
                        if q2:
                            q = q2
                    _add_query_sample(msgs_prefix=msgs2, q=q, hop=2)

            n_pos = sum(1 for s in samples if s["metrics"].get("answer_in_snippets"))
            if len(samples) < 2:
                n_skip += 1
                print(
                    f"[{i}/{len(pending)}] qid={qid} skip=too_few samples={len(samples)}",
                    flush=True,
                )
                continue

            def key(s: dict[str, Any]) -> tuple[int, int]:
                m = s["metrics"]
                return (int(bool(m.get("answer_in_snippets"))), int(m.get("score") or 0))

            samples.sort(key=key)
            worst, best = samples[0], samples[-1]
            if key(best) <= key(worst):
                n_skip += 1
                print(
                    f"[{i}/{len(pending)}] qid={qid} skip=tied "
                    f"samples={len(samples)} snip_pos={n_pos}",
                    flush=True,
                )
                continue
            if args.require_snip_diff and (
                bool(best["metrics"].get("answer_in_snippets"))
                == bool(worst["metrics"].get("answer_in_snippets"))
            ):
                n_skip += 1
                print(
                    f"[{i}/{len(pending)}] qid={qid} skip=no_snip_diff "
                    f"samples={len(samples)} snip_pos={n_pos}",
                    flush=True,
                )
                continue
            if best["query"].strip().lower() == worst["query"].strip().lower():
                n_skip += 1
                continue

            pair = {
                "query_id": qid,
                "split": "train",
                "goal": goal,
                "chosen_query": best["query"],
                "rejected_query": worst["query"],
                "chosen_queries": [best["query"]],
                "rejected_queries": [worst["query"]],
                "chosen_hop": best.get("hop"),
                "rejected_hop": worst.get("hop"),
                "chosen_metrics": best["metrics"],
                "rejected_metrics": worst["metrics"],
                "messages_chosen": best["messages"],
                "messages_rejected": worst["messages"],
                "group_size": args.group_size,
                "n_samples": len(samples),
                "n_snip_pos": n_pos,
                "snippet_max_tokens": int(tools.snippet_max_tokens),
                "action": "search_query",
                "seconds": round(time.time() - t_ep, 2),
            }
            fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
            fout.flush()
            pairs_this += 1
            print(
                f"[{i}/{len(pending)}] qid={qid} pairs+={pairs_this} "
                f"hop={best.get('hop')} snip_pos={n_pos}/{len(samples)} "
                f"q={best['query'][:60]!r} "
                f"sec={pair['seconds']}",
                flush=True,
            )

    # summary over full out file
    all_pairs = []
    if args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    all_pairs.append(json.loads(line))
                except Exception:
                    continue
    summary = {
        "out": str(args.out),
        "n_tasks_this_run": len(pending),
        "n_pairs_this_run": pairs_this,
        "n_pairs_total": len(all_pairs),
        "n_skip_this_run": n_skip,
        "frac_chosen_answer_in_snippets": (
            sum(
                1
                for p in all_pairs
                if (p.get("chosen_metrics") or {}).get("answer_in_snippets")
            )
            / len(all_pairs)
            if all_pairs
            else 0.0
        ),
        "frac_rejected_answer_in_snippets": (
            sum(
                1
                for p in all_pairs
                if (p.get("rejected_metrics") or {}).get("answer_in_snippets")
            )
            / len(all_pairs)
            if all_pairs
            else 0.0
        ),
        "elapsed_sec_this_run": round(time.time() - t0, 1),
        "require_snip_diff": args.require_snip_diff,
        "snippet_max_tokens": int(cfg.get("snippet_max_tokens", 2048)),
        "main_adapter": str(args.main_adapter),
        "sub_adapter": str(args.sub_adapter),
        "protocol": "first_search_query_only_snip2048",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SUB_QUERY_PREF_OK")


if __name__ == "__main__":
    main()
