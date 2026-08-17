#!/usr/bin/env python3
"""Evaluate Main+Sub multi-agent on the custom holdout split.

Uses trained LoRA adapters; no protocol_guard (model decides SPAWN/ANSWER).

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_holdout_multi_agent.py \\
    --config configs/multi_agent.yaml \\
    --out outputs/eval_holdout_multi_agent.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.splits import load_or_create_split
from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.wrapper import MultiAgentSearchWrapper


def _resolve_model(cfg) -> str:
    p = cfg.get("model_path")
    if p and Path(p).exists():
        return str(p)
    return str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))


def _has_adapter(p: Path, role: str) -> bool:
    return (p / "adapter_config.json").exists() or (
        p / role / "adapter_config.json"
    ).exists()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "multi_agent.yaml")
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "eval_holdout_multi_agent.jsonl",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs" / "eval_holdout_multi_agent_summary.json",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max holdout tasks (0=all)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip query_ids already present in --out",
    )
    ap.add_argument(
        "--shard",
        type=str,
        default="",
        help="Optional k/n shard of the selected task list (0-based k)",
    )
    ap.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Optional JSON list of query_ids to evaluate (intersects selected subset)",
    )
    ap.add_argument(
        "--subset",
        type=str,
        default="holdout",
        choices=("holdout", "train", "all"),
        help="Which split to evaluate: holdout (default), train, or all decrypted ids",
    )
    ap.add_argument(
        "--skip-ids-file",
        type=Path,
        default=None,
        help="Optional JSON list of query_ids to skip (in addition to --resume)",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--fixed-reports",
        type=Path,
        default=None,
        help="JSONL of {query_id, reports}; inject as task['fixed_reports'] (ANSWER-only)",
    )
    ap.add_argument(
        "--reports-out",
        type=Path,
        default=None,
        help="Optional JSONL to dump live episode reports for replay ANSWER-only",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional tag written into each result row / summary",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dec = ROOT / cfg["decrypted_jsonl"]
    split = load_or_create_split(dec, args.split)
    holdout = {str(x) for x in split["holdout_ids"]}
    train_ids = {str(x) for x in split["train_ids"]}
    if args.subset == "holdout":
        allow = holdout
    elif args.subset == "train":
        allow = train_ids
    else:
        allow = holdout | train_ids

    fixed_map: dict[str, list] = {}
    if args.fixed_reports is not None:
        with args.fixed_reports.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qid = str(rec.get("query_id") or "")
                reps = rec.get("reports") or []
                if qid and reps:
                    fixed_map[qid] = list(reps)
        print(f"[eval] fixed_reports loaded={len(fixed_map)} from {args.fixed_reports}")

    all_tasks = load_decrypted_jsonl(dec)
    tasks = [t for t in all_tasks if str(t.get("query_id")) in allow]
    # stable order
    tasks.sort(
        key=lambda t: (
            0,
            int(t["query_id"]),
        )
        if str(t["query_id"]).isdigit()
        else (1, str(t["query_id"]))
    )
    if args.ids_file is not None:
        want = {str(x) for x in json.loads(args.ids_file.read_text())}
        tasks = [t for t in tasks if str(t.get("query_id")) in want]
    if fixed_map:
        # Only evaluate ids that have fixed reports (paired fixed-evidence arm).
        before = len(tasks)
        tasks = [t for t in tasks if str(t.get("query_id")) in fixed_map]
        print(f"[eval] fixed_reports filter: {before} → {len(tasks)}")
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if args.shard:
        try:
            k_s, n_s = args.shard.split("/", 1)
            k, n = int(k_s), int(n_s)
        except Exception as e:
            raise SystemExit(f"invalid --shard {args.shard!r}, expected k/n") from e
        if n <= 0 or k < 0 or k >= n:
            raise SystemExit(f"invalid --shard {args.shard!r}: need 0<=k<n")
        tasks = [t for i, t in enumerate(tasks) if i % n == k]
        print(f"[eval] shard={k}/{n} selected={len(tasks)}")

    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(str(json.loads(line).get("query_id")))
                except Exception:
                    continue
        print(f"[eval] resume: skip {len(done)} done")
    if args.skip_ids_file is not None:
        skip = {str(x) for x in json.loads(args.skip_ids_file.read_text())}
        done |= skip
        print(f"[eval] skip-ids-file: +{len(skip)} (done_total={len(done)})")

    pending = [t for t in tasks if str(t.get("query_id")) not in done]
    print(
        f"[eval] subset={args.subset} allow={len(allow)} "
        f"holdout={len(holdout)} train={len(train_ids)} "
        f"selected={len(tasks)} pending={len(pending)} "
        f"device={cfg.get('device', 'cuda')}"
    )

    tools = BrowseCompPlusTools.from_bm25(
        index_path=ROOT / cfg["index_path"],
        browsecomp_plus_root=ROOT
        / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
        include_get_document=bool(cfg.get("include_get_document", False)),
        auto_append_documents=int(cfg.get("auto_append_documents", 0)),
        doc_max_tokens=int(cfg.get("doc_max_tokens", 2048)),
        passage_window=str(cfg.get("passage_window", "head")),
    )
    print(
        f"[eval] tools snippet={cfg.get('snippet_max_tokens', 512)} "
        f"get_document={bool(cfg.get('include_get_document', False))} "
        f"auto_append={int(cfg.get('auto_append_documents', 0))} "
        f"doc_max_tokens={int(cfg.get('doc_max_tokens', 2048))} "
        f"passage_window={cfg.get('passage_window', 'head')}"
    )

    dual = DualLoRAModel(
        model_path=_resolve_model(cfg),
        device=cfg.get("device", "cuda"),
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    main_ck = ROOT / cfg.get("main_adapter", "checkpoints/bc_main")
    sub_ck = ROOT / cfg.get("sub_adapter", "checkpoints/bc_sub")
    if not _has_adapter(main_ck, "main"):
        raise SystemExit(f"missing main adapter: {main_ck}")
    if not _has_adapter(sub_ck, "sub"):
        raise SystemExit(f"missing sub adapter: {sub_ck}")
    print(f"[eval] load main={main_ck}")
    dual.load_adapter("main", main_ck)
    print(f"[eval] load sub={sub_ck}")
    dual.load_adapter("sub", sub_ck)

    traj_dir = ROOT / cfg.get(
        "eval_trajectory_dir", "trajectories/eval_holdout_multi_agent"
    )
    wrapper = MultiAgentSearchWrapper(
        dual=dual,
        tools=tools,
        evaluator=BrowseCompPlusEvaluator(mode="exact_match"),
        trajectory_dir=str(traj_dir),
        max_main_rounds=int(cfg.get("max_main_rounds", 3)),
        initial_budget=int(cfg.get("initial_budget", 6)),
        sub_max_turns=int(cfg.get("sub_max_turns", 4)),
        max_jobs_per_spawn=int(cfg.get("max_jobs_per_spawn", 2)),
        main_max_new_tokens=int(cfg.get("main_max_new_tokens", 512)),
        sub_max_new_tokens=int(cfg.get("sub_max_new_tokens", 1024)),
        lambda_cost=float(cfg.get("lambda_cost", 0.05)),
        cost_norm=float(cfg.get("cost_norm", 10.0)),
        multihop_search=bool(cfg.get("multihop_search", False)),
        enforce_query_guards=bool(cfg.get("enforce_query_guards", True)),
    )
    # greedy-ish eval
    wrapper.main.temperature = float(args.temperature)
    wrapper.sub.temperature = float(args.temperature)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    if args.reports_out is not None:
        args.reports_out.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume or not args.reports_out.exists():
            args.reports_out.write_text("", encoding="utf-8")

    n_ok = n_err = n_correct = 0
    sum_reward = 0.0
    t0 = time.time()
    with args.out.open(mode, encoding="utf-8") as fout:
        for i, task in enumerate(pending, 1):
            qid = str(task.get("query_id"))
            t_ep = time.time()
            try:
                # normalize keys for wrapper
                row = {
                    **task,
                    "question": task.get("question") or task.get("query"),
                    "answer": task.get("answer") or task.get("gold_answer"),
                }
                if fixed_map:
                    row["fixed_reports"] = fixed_map[qid]
                result = wrapper.run(row)
                correct = float(result.get("answer_score") or 0.0) >= 0.5
                reports = result.get("reports") or []
                rec = {
                    "query_id": qid,
                    "tag": args.tag or None,
                    "correct": correct,
                    "answer_score": result.get("answer_score"),
                    "reward": result.get("reward"),
                    "cost": result.get("cost"),
                    "final_answer": result.get("final_answer"),
                    "gold_answer": row.get("answer"),
                    "saw_spawn": result.get("saw_spawn"),
                    "saw_sub_search": result.get("saw_sub_search"),
                    "saw_sub_report": result.get("saw_sub_report"),
                    "n_reports": len(reports) if reports else result.get("n_reports"),
                    "n_search": result.get("n_search"),
                    "n_get_document": result.get("n_get_document"),
                    "spawn_count": result.get("spawn_count"),
                    "gold_doc_hit": result.get("gold_doc_hit"),
                    "fixed_reports": bool(fixed_map),
                    "trajectory_path": result.get("trajectory_path"),
                    "seconds": round(time.time() - t_ep, 2),
                    "error": None,
                }
                if args.reports_out is not None and reports:
                    with args.reports_out.open("a", encoding="utf-8") as rf:
                        rf.write(
                            json.dumps(
                                {
                                    "query_id": qid,
                                    "reports": reports,
                                    "n_docs": len(reports),
                                    "source": "live_eval",
                                    "tag": args.tag or None,
                                    "correct": correct,
                                    "gold_doc_hit": result.get("gold_doc_hit"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                n_ok += 1
                n_correct += int(correct)
                sum_reward += float(result.get("reward") or 0.0)
            except Exception as e:
                n_err += 1
                rec = {
                    "query_id": qid,
                    "correct": False,
                    "error": str(e)[:500],
                    "seconds": round(time.time() - t_ep, 2),
                }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done_n = n_ok + n_err
            acc = n_correct / max(1, n_ok)
            print(
                f"[{done_n}/{len(pending)}] qid={qid} "
                f"correct={rec.get('correct')} "
                f"ans={str(rec.get('final_answer') or '')[:60]!r} "
                f"acc={acc:.3f} err={n_err} "
                f"sec={rec.get('seconds')}"
            )

    # full summary including resumed rows
    all_rows = []
    if args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    all_rows.append(json.loads(line))
                except Exception:
                    continue
    scored = [r for r in all_rows if r.get("error") is None]
    n_correct = sum(1 for r in scored if r.get("correct"))
    by_split: dict[str, list] = {"holdout": [], "train": [], "other": []}
    for r in scored:
        qid = str(r.get("query_id"))
        if qid in holdout:
            by_split["holdout"].append(r)
        elif qid in train_ids:
            by_split["train"].append(r)
        else:
            by_split["other"].append(r)

    def _acc(rows: list) -> dict:
        n = len(rows)
        c = sum(1 for r in rows if r.get("correct"))
        return {"n": n, "n_correct": c, "accuracy": (c / n) if n else 0.0}

    summary = {
        "out": str(args.out),
        "subset": args.subset,
        "n_rows": len(all_rows),
        "n_scored": len(scored),
        "n_correct": n_correct,
        "n_errors": sum(1 for r in all_rows if r.get("error")),
        "accuracy": (n_correct / len(scored) if scored else 0.0),
        "mean_reward": (
            sum(float(r.get("reward") or 0) for r in scored) / len(scored)
            if scored
            else 0.0
        ),
        "mean_answer_score": (
            sum(float(r.get("answer_score") or 0) for r in scored) / len(scored)
            if scored
            else 0.0
        ),
        "frac_saw_spawn": (
            sum(1 for r in scored if r.get("saw_spawn")) / len(scored) if scored else 0.0
        ),
        "frac_saw_sub_search": (
            sum(1 for r in scored if r.get("saw_sub_search")) / len(scored)
            if scored
            else 0.0
        ),
        "frac_saw_sub_report": (
            sum(1 for r in scored if r.get("saw_sub_report")) / len(scored)
            if scored
            else 0.0
        ),
        "by_split": {k: _acc(v) for k, v in by_split.items()},
        "elapsed_sec_this_run": round(time.time() - t0, 1),
        "holdout_size": len(holdout),
        "train_size": len(train_ids),
        "main_adapter": str(main_ck),
        "sub_adapter": str(sub_ck),
        "protocol_guard": False,
        "fixed_reports": str(args.fixed_reports) if args.fixed_reports else None,
        "tag": args.tag or None,
        "temperature": args.temperature,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("EVAL_HOLDOUT_OK")


if __name__ == "__main__":
    main()
