#!/usr/bin/env python3
"""Oracle-subgoal Sub-only leak diagnosis (Main frozen / unused).

On live_em failures: build oracle goals from gold evidence titles → run live Sub
→ measure where gold answer string is lost among:
  SPAWN/oracle goal → retrieval snippets → Sub report.

Also offline-analyzes existing live trajectories' Main SPAWN goals for the same
stage histogram (no Main generation).

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/diag_oracle_subgoal_sub_only.py \\
    --live-jsonl outputs/eval_main_only_em_live_holdout.jsonl \\
    --shard 0/4 --limit 0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.teacher import _title_from_doc
from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.search_state import empty_search_state
from multi_agent.sub_agent import SubAgent
from rl.reward import (
    docids_from_tool_calls,
    gold_doc_ids_from_task,
    gold_in_retrieval_text,
    retrieval_texts_from_tool_calls,
)


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().casefold())


def answer_in_texts(gold: str, texts: list[str]) -> bool:
    return gold_in_retrieval_text(gold, texts)


def report_texts(report: dict[str, Any] | None) -> list[str]:
    if not report:
        return []
    out: list[str] = []
    for k in ("claims", "evidence", "sources"):
        v = report.get(k)
        if isinstance(v, list):
            out.extend(str(x) for x in v)
        elif v:
            out.append(str(v))
    return out


def first_loss_stage(
    *,
    answer_in_goal: bool,
    answer_in_snippets: bool,
    answer_in_report: bool,
    goal_is_oracle: bool,
) -> str:
    """Where answer string first disappears along goal → snippet → report."""
    if answer_in_goal and goal_is_oracle:
        # Oracle goal already leaks answer — still track downstream.
        if answer_in_snippets and answer_in_report:
            return "retained_with_goal_leak"
        if answer_in_snippets and not answer_in_report:
            return "lost_at_report"
        if not answer_in_snippets:
            return "lost_at_retrieval"
    if not answer_in_goal:
        # Expected for title-oracle / many Main SPAWNs: answer not in goal text.
        if not answer_in_snippets:
            return "lost_at_retrieval"
        if not answer_in_report:
            return "lost_at_report"
        return "retained"
    # Live Main goal somehow contained answer
    if not answer_in_snippets:
        return "lost_at_retrieval"
    if not answer_in_report:
        return "lost_at_report"
    return "retained"


def oracle_goals_from_task(
    task: dict[str, Any],
    *,
    max_goals: int = 2,
    prefer_gold: bool = True,
    leak_answer: bool = False,
) -> list[dict[str, Any]]:
    gold = str(task.get("answer") or task.get("gold_answer") or "")
    docs = list(task.get("gold_docs") or []) if prefer_gold else []
    if not docs:
        docs = list(task.get("evidence_docs") or task.get("gold_docs") or [])
    docs = docs[:max_goals]
    goals: list[dict[str, Any]] = []
    for i, doc in enumerate(docs):
        title = _title_from_doc(doc)
        goal = f"Find evidence about: {title} (related to the question)."
        if leak_answer and gold.strip():
            goal = f"{goal} The answer involves: {gold.strip()[:80]}"
        goals.append(
            {
                "agent_id": f"oracle_sub_{i}",
                "goal": goal,
                "docid": str(doc.get("docid") or ""),
                "title": title,
            }
        )
    if not goals:
        q = str(task.get("question") or task.get("query") or "")
        goals.append(
            {
                "agent_id": "oracle_sub_0",
                "goal": f"Gather evidence to help answer: {q[:200]}",
                "docid": "",
                "title": "",
            }
        )
    return goals


def analyze_bundle(
    *,
    gold: str,
    goals: list[str],
    tool_calls: list[dict[str, Any]],
    reports: list[dict[str, Any]],
    task: dict[str, Any],
    goal_is_oracle: bool,
) -> dict[str, Any]:
    ans_goal = answer_in_texts(gold, goals)
    snips = retrieval_texts_from_tool_calls(tool_calls)
    ans_snip = answer_in_texts(gold, snips)
    rtexts: list[str] = []
    for r in reports:
        rep = r.get("report") if isinstance(r, dict) and "report" in r else r
        if isinstance(rep, dict):
            rtexts.extend(report_texts(rep))
        # also goal field on wrapper report entries
    ans_rep = answer_in_texts(gold, rtexts)
    gold_ids = gold_doc_ids_from_task(task)
    retrieved = docids_from_tool_calls(tool_calls)
    gdoc_hit = bool(gold_ids & retrieved)
    stage = first_loss_stage(
        answer_in_goal=ans_goal,
        answer_in_snippets=ans_snip,
        answer_in_report=ans_rep,
        goal_is_oracle=goal_is_oracle,
    )
    # Evidence corpus prior
    evid_texts = []
    for d in (task.get("evidence_docs") or []) + (task.get("gold_docs") or []):
        if isinstance(d, dict):
            evid_texts.append(str(d.get("text") or ""))
    return {
        "answer_in_goal": ans_goal,
        "answer_in_snippets": ans_snip,
        "answer_in_report": ans_rep,
        "answer_in_evidence_docs": answer_in_texts(gold, evid_texts),
        "gold_doc_hit": float(gdoc_hit),
        "retrieved_gold_docids": sorted(gold_ids & retrieved),
        "n_search": sum(1 for tc in tool_calls if (tc.get("name") or "") == "search"),
        "n_goals": len(goals),
        "n_reports": len(reports),
        "first_loss_stage": stage,
    }


def load_live_episode(path: Path) -> dict[str, Any] | None:
    if not path or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def offline_live_stages(episode: dict[str, Any], gold: str, task: dict[str, Any]) -> dict[str, Any]:
    steps = episode.get("steps") or []
    goals: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for s in steps:
        role = s.get("role")
        if role == "main":
            act = s.get("action") or {}
            if (act.get("action") or "").upper() == "SPAWN":
                for job in act.get("jobs") or []:
                    g = job.get("goal") if isinstance(job, dict) else None
                    if g:
                        goals.append(str(g))
        elif role == "sub":
            tool_calls.extend(list(s.get("tool_calls") or []))
            if s.get("report"):
                reports.append({"report": s.get("report"), "goal": (s.get("observation") or {}).get("goal")})
            # goals also from observation
            obs = s.get("observation") or {}
            if obs.get("goal"):
                goals.append(str(obs["goal"]))
    # dedupe goals keep order
    seen = set()
    goals_u = []
    for g in goals:
        if g not in seen:
            seen.add(g)
            goals_u.append(g)
    metrics = analyze_bundle(
        gold=gold,
        goals=goals_u,
        tool_calls=tool_calls,
        reports=reports,
        task=task,
        goal_is_oracle=False,
    )
    metrics["goals"] = goals_u[:6]
    return metrics


def slim_tool_calls(tool_calls: list[dict[str, Any]], max_snips: int = 8) -> list[dict[str, Any]]:
    out = []
    n = 0
    for tc in tool_calls or []:
        if (tc.get("name") or "") != "search":
            continue
        rows = []
        for row in (tc.get("metadata") or {}).get("results") or []:
            if not isinstance(row, dict):
                continue
            rows.append(
                {
                    "docid": row.get("docid"),
                    "snippet": str(row.get("snippet") or "")[:240],
                }
            )
            n += 1
            if n >= max_snips:
                break
        out.append(
            {
                "query": (tc.get("args") or {}).get("query"),
                "results": rows,
            }
        )
        if n >= max_snips:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eval_main_only_em_live_holdout.yaml",
    )
    ap.add_argument(
        "--live-jsonl",
        type=Path,
        default=ROOT / "outputs" / "eval_main_only_em_live_holdout.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "diag_oracle_subgoal.jsonl",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs" / "diag_oracle_subgoal_summary.json",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=str, default="")
    ap.add_argument("--max-goals", type=int, default=2)
    ap.add_argument("--tool-budget", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--leak-answer", action="store_true")
    ap.add_argument(
        "--offline-only",
        action="store_true",
        help="Only analyze live trajectories; do not run Sub",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--fails-only",
        action="store_true",
        default=True,
        help="Only live_em incorrect ids (default)",
    )
    ap.add_argument("--include-correct", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dec = ROOT / cfg["decrypted_jsonl"]
    tasks_by_id = {
        str(t.get("query_id")): t for t in load_decrypted_jsonl(dec)
    }

    live_rows = []
    with args.live_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            live_rows.append(json.loads(line))
    if not args.include_correct:
        live_rows = [r for r in live_rows if not r.get("correct") and not r.get("error")]
    live_rows.sort(
        key=lambda r: int(r["query_id"])
        if str(r.get("query_id", "")).isdigit()
        else 10**9
    )
    if args.shard:
        k_s, n_s = args.shard.split("/", 1)
        k, n = int(k_s), int(n_s)
        live_rows = [r for i, r in enumerate(live_rows) if i % n == k]
        print(f"[diag] shard={k}/{n} selected={len(live_rows)}")
    if args.limit > 0:
        live_rows = live_rows[: args.limit]

    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(str(json.loads(line).get("query_id")))
                except Exception:
                    continue
        print(f"[diag] resume skip={len(done)}")

    pending = [r for r in live_rows if str(r.get("query_id")) not in done]
    print(f"[diag] pending={len(pending)} offline_only={args.offline_only}")

    sub = None
    if not args.offline_only:
        model_path = cfg.get("model_path") or cfg.get("model_name_or_path")
        if not model_path or not Path(str(model_path)).exists():
            model_path = str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))
        dual = DualLoRAModel(
            model_path=str(model_path),
            device=cfg.get("device", "cuda:0"),
            bf16=bool(cfg.get("bf16", True)),
            lora_rank=int(cfg.get("lora_rank", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
        )
        # Main unused; load BC main only to satisfy DualLoRA. Sub = golddoc.
        main_ck = ROOT / cfg.get("main_adapter", "checkpoints/bc_main")
        # Prefer frozen BC main for this diag (do not depend on RL main)
        bc_main = ROOT / "checkpoints" / "bc_main"
        if (bc_main / "main" / "adapter_config.json").exists() or (
            bc_main / "adapter_config.json"
        ).exists():
            main_ck = bc_main
        sub_ck = ROOT / cfg.get("sub_adapter", "checkpoints/bc_sub_golddoc")
        print(f"[diag] load main(frozen unused)={main_ck}")
        dual.load_adapter("main", main_ck)
        print(f"[diag] load sub={sub_ck}")
        dual.load_adapter("sub", sub_ck)

        tools = BrowseCompPlusTools.from_bm25(
            index_path=ROOT / cfg["index_path"],
            browsecomp_plus_root=ROOT
            / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
            k=int(cfg.get("top_k", 5)),
            snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
            include_get_document=bool(cfg.get("include_get_document", False)),
        )

        def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
            return dual.generate(
                role,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        sub = SubAgent(
            generate_fn=generate_fn,
            tools=tools,
            max_turns=int(cfg.get("sub_max_turns", 6)),
            max_new_tokens=int(cfg.get("sub_max_new_tokens", 512)),
            temperature=float(args.temperature),
            multihop=bool(cfg.get("multihop_search", True)),
            enforce_query_guards=bool(cfg.get("enforce_query_guards", True)),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    t0 = time.time()
    stage_oracle: Counter[str] = Counter()
    stage_live: Counter[str] = Counter()
    n_ok = 0

    with args.out.open(mode, encoding="utf-8") as fout:
        for i, live in enumerate(pending, 1):
            qid = str(live.get("query_id"))
            task = tasks_by_id.get(qid)
            if not task:
                print(f"[diag] missing task qid={qid}")
                continue
            gold = str(task.get("answer") or live.get("gold_answer") or "")
            question = str(task.get("question") or task.get("query") or "")
            t_ep = time.time()

            # --- Offline: live Main SPAWN path ---
            live_metrics = None
            ep_path = live.get("trajectory_path")
            ep = load_live_episode(Path(ep_path)) if ep_path else None
            if ep:
                live_metrics = offline_live_stages(ep, gold, task)
                stage_live[live_metrics["first_loss_stage"]] += 1

            # --- Oracle goals ---
            o_goals = oracle_goals_from_task(
                task,
                max_goals=args.max_goals,
                leak_answer=bool(args.leak_answer),
            )
            oracle_goal_strs = [g["goal"] for g in o_goals]

            oracle_metrics = None
            oracle_reports: list[dict[str, Any]] = []
            all_tool_calls: list[dict[str, Any]] = []
            if not args.offline_only and sub is not None:
                search_state = empty_search_state(question)
                for ginfo in o_goals:
                    out = sub.run(
                        goal=ginfo["goal"],
                        context={"question": question, "round_id": 0},
                        tool_budget=int(args.tool_budget),
                        search_state=search_state,
                    )
                    all_tool_calls.extend(list(out.get("tool_calls") or []))
                    oracle_reports.append(
                        {
                            "agent_id": ginfo["agent_id"],
                            "goal": ginfo["goal"],
                            "docid": ginfo.get("docid"),
                            "report": out.get("report") or {},
                            "n_search": out.get("n_search"),
                        }
                    )
                    # multihop: keep evolving search_state if Sub returns updates via tools only;
                    # empty_search_state merge not exposed — ok for diag.
                oracle_metrics = analyze_bundle(
                    gold=gold,
                    goals=oracle_goal_strs,
                    tool_calls=all_tool_calls,
                    reports=oracle_reports,
                    task=task,
                    goal_is_oracle=True,
                )
                stage_oracle[oracle_metrics["first_loss_stage"]] += 1

            rec = {
                "query_id": qid,
                "gold_answer": gold,
                "live_correct": bool(live.get("correct")),
                "live_gold_doc_hit": live.get("gold_doc_hit"),
                "live_final_answer": live.get("final_answer"),
                "oracle_goals": o_goals,
                "live_path": live_metrics,
                "oracle_path": oracle_metrics,
                "oracle_reports": [
                    {
                        "agent_id": r.get("agent_id"),
                        "goal": r.get("goal"),
                        "docid": r.get("docid"),
                        "report": r.get("report"),
                        "n_search": r.get("n_search"),
                    }
                    for r in oracle_reports
                ],
                "oracle_tool_calls_slim": slim_tool_calls(all_tool_calls)
                if all_tool_calls
                else None,
                "seconds": round(time.time() - t_ep, 2),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_ok += 1
            o_stage = (oracle_metrics or {}).get("first_loss_stage")
            l_stage = (live_metrics or {}).get("first_loss_stage")
            print(
                f"[{i}/{len(pending)}] qid={qid} "
                f"live_stage={l_stage} oracle_stage={o_stage} "
                f"oracle_gdoc={(oracle_metrics or {}).get('gold_doc_hit')} "
                f"sec={rec['seconds']}",
                flush=True,
            )

    # Aggregate full out file (incl resume)
    rows = []
    if args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue

    def hist(key_path: str) -> dict[str, Any]:
        c: Counter[str] = Counter()
        n_ans = n_snip = n_rep = n_gdoc = 0
        n = 0
        for r in rows:
            m = r.get(key_path) or {}
            if not m:
                continue
            n += 1
            c[str(m.get("first_loss_stage") or "unknown")] += 1
            n_ans += int(bool(m.get("answer_in_goal")))
            n_snip += int(bool(m.get("answer_in_snippets")))
            n_rep += int(bool(m.get("answer_in_report")))
            n_gdoc += int(float(m.get("gold_doc_hit") or 0) >= 0.5)
        return {
            "n": n,
            "first_loss_stage": dict(c),
            "frac_answer_in_goal": n_ans / n if n else 0.0,
            "frac_answer_in_snippets": n_snip / n if n else 0.0,
            "frac_answer_in_report": n_rep / n if n else 0.0,
            "frac_gold_doc_hit": n_gdoc / n if n else 0.0,
        }

    summary = {
        "out": str(args.out),
        "n_rows": len(rows),
        "elapsed_sec_this_run": round(time.time() - t0, 1),
        "offline_only": bool(args.offline_only),
        "leak_answer": bool(args.leak_answer),
        "live_path": hist("live_path"),
        "oracle_path": hist("oracle_path"),
        "training_split_hint": {
            "if_lost_at_retrieval_dominates": "train Sub retrieval / query (golddoc search-step)",
            "if_lost_at_report_dominates": "train Sub report generation given snippets",
            "if_retained_but_live_fails": "Main ANSWER / SPAWN under noisy reports (less likely given prior paired eval)",
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("DIAG_ORACLE_SUBGOAL_OK")


if __name__ == "__main__":
    main()
