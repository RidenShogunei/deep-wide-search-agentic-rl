#!/usr/bin/env python3
"""Build Main SPAWN preference pairs with frozen Sub evidence labels.

For each train question:
  1) Sample K SPAWN goals from Main (ANSWER rejected / resampled)
  2) Execute each goal with frozen Sub
  3) Label by answer_in_snippets / answer_in_report / gold_doc_hit
  4) Emit chosen/rejected preference JSONL when scores differ

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/build_main_spawn_pref.py --limit 8 --group-size 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.splits import load_or_create_split
from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.main_agent import MainAgent
from multi_agent.schemas import MAIN_SYSTEM_PROMPT, ActionSpawn, SpawnJob, parse_main_action
from multi_agent.search_state import empty_search_state
from multi_agent.sub_agent import SubAgent
from rl.spawn_pref_metrics import evidence_score, spawn_action_json


def _obs(question: str, budget: int = 8) -> dict[str, Any]:
    return {
        "question": question,
        "state": {"phase": "init", "spawned": 0},
        "search_state": empty_search_state(question),
        "reports": [],
        "budget": budget,
    }


def _messages_for_spawn(obs: dict[str, Any], action: dict[str, Any]) -> list[dict[str, str]]:
    user = (
        "Current planner observation (JSON):\n"
        + json.dumps(obs, ensure_ascii=False, indent=2)
        + "\n\nUse SearchState (unknown_constraints / hypotheses). "
        "SPAWN focused multi-hop goals or ANSWER. Output one JSON object only."
    )
    return [
        {"role": "system", "content": MAIN_SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
    ]


def _sample_spawn(
    main: MainAgent,
    obs: dict[str, Any],
    *,
    max_tries: int = 4,
) -> tuple[ActionSpawn | None, dict[str, Any] | None]:
    last_gen = None
    for _ in range(max_tries):
        action, gen = main.act(obs)
        last_gen = gen
        if isinstance(action, ActionSpawn) and action.jobs:
            return action, gen
        # If model ANSWERs early, force a SPAWN shell with question as goal
        # only as last resort — prefer resampling.
    # last resort: parse text for SPAWN or synthesize
    text = (last_gen or {}).get("text") or ""
    action = parse_main_action(text)
    if isinstance(action, ActionSpawn) and action.jobs:
        return action, last_gen
    q = str(obs.get("question") or "")[:200]
    return (
        ActionSpawn(
            jobs=[SpawnJob(goal=f"Gather evidence to answer: {q}", budget="4")]
        ),
        last_gen,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eval_main_only_em_live_holdout.yaml",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "bc" / "main_spawn_pref.jsonl")
    ap.add_argument(
        "--candidates-out",
        type=Path,
        default=ROOT / "outputs" / "main_spawn_pref_candidates.jsonl",
    )
    ap.add_argument("--summary", type=Path, default=ROOT / "outputs" / "main_spawn_pref_summary.json")
    ap.add_argument("--group-size", type=int, default=4, help="K SPAWN samples per question")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=str, default="")
    ap.add_argument("--tool-budget", type=int, default=4)
    ap.add_argument("--main-temperature", type=float, default=0.9)
    ap.add_argument("--sub-temperature", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--main-adapter",
        type=Path,
        default=ROOT / "checkpoints" / "bc_main",
    )
    ap.add_argument(
        "--sub-adapter",
        type=Path,
        default=ROOT / "checkpoints" / "bc_sub_golddoc",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dec = ROOT / cfg["decrypted_jsonl"]
    split = load_or_create_split(dec, ROOT / cfg.get("split_ids", "data/bc/split_ids.json"))
    train_ids = set(split["train_ids"])
    tasks = [t for t in load_decrypted_jsonl(dec) if str(t.get("query_id")) in train_ids]
    tasks.sort(
        key=lambda t: int(t["query_id"]) if str(t.get("query_id", "")).isdigit() else 10**9
    )
    if args.shard:
        k_s, n_s = args.shard.split("/", 1)
        k, n = int(k_s), int(n_s)
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
        print(f"[spawn_pref] shard={k}/{n} tasks={len(tasks)}")
    if args.limit > 0:
        tasks = tasks[: args.limit]

    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    done.add(str(json.loads(line).get("query_id")))
                except Exception:
                    continue
        print(f"[spawn_pref] resume skip={len(done)}")
    pending = [t for t in tasks if str(t.get("query_id")) not in done]
    print(f"[spawn_pref] pending={len(pending)} K={args.group_size}")

    model_path = cfg.get("model_path") or cfg.get("model_name_or_path")
    if not model_path or not Path(str(model_path)).exists():
        snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots"
        cands = list(snap.glob("*")) if snap.exists() else []
        model_path = str(cands[0]) if cands else str(cfg.get("model_name_or_path"))

    dual = DualLoRAModel(
        model_path=str(model_path),
        device=cfg.get("device", "cuda:0"),
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    print(f"[spawn_pref] main={args.main_adapter} (ANSWER frozen via SPAWN-only sampling)")
    dual.load_adapter("main", args.main_adapter)
    print(f"[spawn_pref] sub={args.sub_adapter} (frozen)")
    dual.load_adapter("sub", args.sub_adapter)

    tools = BrowseCompPlusTools.from_bm25(
        index_path=ROOT / cfg["index_path"],
        browsecomp_plus_root=ROOT
        / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
        include_get_document=False,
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
    sub = SubAgent(
        generate_fn=generate_fn,
        tools=tools,
        max_turns=int(cfg.get("sub_max_turns", 6)),
        max_new_tokens=int(cfg.get("sub_max_new_tokens", 512)),
        temperature=float(args.sub_temperature),
        multihop=bool(cfg.get("multihop_search", True)),
        enforce_query_guards=bool(cfg.get("enforce_query_guards", True)),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.candidates_out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    n_pair = n_skip = 0
    t0 = time.time()

    with args.out.open(mode, encoding="utf-8") as fout, args.candidates_out.open(
        mode, encoding="utf-8"
    ) as fcan:
        for i, task in enumerate(pending, 1):
            qid = str(task.get("query_id"))
            question = str(task.get("question") or task.get("query") or "")
            gold = str(task.get("answer") or "")
            obs = _obs(question)
            t_ep = time.time()
            cands: list[dict[str, Any]] = []

            for k in range(args.group_size):
                spawn, _gen = _sample_spawn(main, obs)
                assert spawn is not None
                # Prefer first job as the preference unit (single-goal ranking).
                job = spawn.jobs[0]
                goal = job.goal if hasattr(job, "goal") else job.get("goal")  # type: ignore[union-attr]
                budget = job.budget if hasattr(job, "budget") else job.get("budget", "4")  # type: ignore[union-attr]
                goal = str(goal or "")[:400]
                sub_out = sub.run(
                    goal=goal,
                    context={"question": question, "round_id": 0},
                    tool_budget=int(args.tool_budget),
                )
                metrics = evidence_score(
                    gold=gold,
                    tool_calls=list(sub_out.get("tool_calls") or []),
                    report=sub_out.get("report") or {},
                    task=task,
                )
                action = spawn_action_json(goal, budget)
                # Keep multi-job SPAWN if model emitted multiple; still score first.
                if len(spawn.jobs) > 1:
                    action = spawn.to_dict()
                cands.append(
                    {
                        "k": k,
                        "goal": goal,
                        "action": action,
                        "metrics": metrics,
                        "report": sub_out.get("report"),
                    }
                )

            fcan.write(
                json.dumps(
                    {"query_id": qid, "gold_answer": gold, "candidates": cands},
                    ensure_ascii=False,
                )
                + "\n"
            )
            fcan.flush()

            # Build preference pair
            ranked = sorted(cands, key=lambda c: int(c["metrics"]["score"]), reverse=True)
            best, worst = ranked[0], ranked[-1]
            if int(best["metrics"]["score"]) <= int(worst["metrics"]["score"]):
                n_skip += 1
                print(
                    f"[{i}/{len(pending)}] qid={qid} SKIP tie/score={best['metrics']['score']} "
                    f"sec={time.time()-t_ep:.1f}",
                    flush=True,
                )
                continue
            # Require chosen to have answerable evidence when possible
            if not best["metrics"]["has_answerable_evidence"] and int(
                best["metrics"]["score"]
            ) < 1:
                n_skip += 1
                print(
                    f"[{i}/{len(pending)}] qid={qid} SKIP weak_best "
                    f"sec={time.time()-t_ep:.1f}",
                    flush=True,
                )
                continue

            pair = {
                "query_id": qid,
                "split": "train",
                "observation": obs,
                "chosen": best["action"],
                "rejected": worst["action"],
                "chosen_metrics": best["metrics"],
                "rejected_metrics": worst["metrics"],
                "messages_chosen": _messages_for_spawn(obs, best["action"]),
                "messages_rejected": _messages_for_spawn(obs, worst["action"]),
                "group_size": args.group_size,
                "seconds": round(time.time() - t_ep, 2),
            }
            fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
            fout.flush()
            n_pair += 1
            print(
                f"[{i}/{len(pending)}] qid={qid} PAIR "
                f"chosen_score={best['metrics']['score']} "
                f"rej_score={worst['metrics']['score']} "
                f"chosen_snip={best['metrics']['answer_in_snippets']} "
                f"sec={pair['seconds']}",
                flush=True,
            )

    # summary over full out
    pairs = []
    if args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    pairs.append(json.loads(line))
                except Exception:
                    continue
    n = len(pairs) or 1
    summary = {
        "out": str(args.out),
        "n_pairs": len(pairs),
        "n_skip_this_run": n_skip,
        "elapsed_sec_this_run": round(time.time() - t0, 1),
        "frac_chosen_answer_in_snippets": sum(
            1 for p in pairs if (p.get("chosen_metrics") or {}).get("answer_in_snippets")
        )
        / n,
        "frac_chosen_answer_in_report": sum(
            1 for p in pairs if (p.get("chosen_metrics") or {}).get("answer_in_report")
        )
        / n,
        "frac_chosen_gdoc": sum(
            1
            for p in pairs
            if float((p.get("chosen_metrics") or {}).get("gold_doc_hit") or 0) >= 0.5
        )
        / n,
        "mean_score_gap": (
            sum(
                int((p.get("chosen_metrics") or {}).get("score") or 0)
                - int((p.get("rejected_metrics") or {}).get("score") or 0)
                for p in pairs
            )
            / n
            if pairs
            else 0.0
        ),
        "main_adapter": str(args.main_adapter),
        "sub_adapter": str(args.sub_adapter),
        "group_size": args.group_size,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("SPAWN_PREF_BUILD_OK")


if __name__ == "__main__":
    main()
