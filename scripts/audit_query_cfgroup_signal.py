#!/usr/bin/env python3
"""Signal audit for counterfactual Query Process-GRPO.

Freeze Main + Sub LoRA. Extract real Sub search states from trajectories.
For each state, sample K queries under the *same* prompt, run BM25 top-5 @
snip512, and measure within-group:

  - answer_visible@512 (primary process signal)
  - new_answer_visible vs prior evidence in the episode
  - duplicate evidence (docid Jaccard vs prior / peers)
  - gold_doc_hit (diagnostic only)
  - optional: Sub report → Main gold ANSWER logprob + free EM

No training. Go/no-go gates are written to the summary JSON.

Example:
  CUDA_VISIBLE_DEVICES=0 python -u scripts/audit_query_cfgroup_signal.py \\
    --config configs/audit_query_cfgroup_signal.yaml \\
    --n-states 64 --group-size 4 --with-downstream
"""

from __future__ import annotations

import argparse
import json
import math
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
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator, normalize_answer
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.main_agent import MainAgent
from multi_agent.schemas import ActionAnswer, parse_sub_report, sub_system_prompt
from multi_agent.search_state import enforce_query_policy
from multi_agent.sub_agent import SubAgent
from rl.grpo_verl import compute_token_logprobs
from rl.reward import (
    docids_from_tool_calls,
    gold_in_retrieval_text,
    retrieval_texts_from_tool_calls,
)
from rl.spawn_pref_metrics import evidence_score


def _resolve_model(cfg: dict[str, Any]) -> str:
    p = cfg.get("model_path")
    if p and Path(p).exists():
        return str(p)
    snap = Path(
        "/home/jinxu/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/"
        "snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    if snap.exists():
        return str(snap)
    return str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def clean_spawn_goal(raw: str) -> str | None:
    """Recover a usable Sub goal from logged Main SPAWN text (may be chat-leaky)."""
    g = (raw or "").strip()
    if not g:
        return None
    # Nested JSON SPAWN blob (common corrupt log).
    if '"action"' in g and "SPAWN" in g and '"goal"' in g:
        m = re.search(r'"goal"\s*:\s*"((?:\\.|[^"\\])*)"', g)
        if m:
            inner = json.loads(f'"{m.group(1)}"')
            g = str(inner).strip()
    # Drop obvious chat-template leakage.
    if "Current planner observation" in g or "\nuser\n" in g:
        g = g.split("Current planner observation")[0].split("\nuser\n")[0].strip()
    g = g.strip().strip('"').strip()
    if len(g) < 8:
        return None
    if g.startswith("{") and "SPAWN" in g:
        return None
    return g[:400]


def _extract_search_query(text: str, goal: str) -> str | None:
    calls = parse_tool_calls(text or "")
    for c in calls:
        if (c.get("name") or "") == "search":
            q = str((c.get("arguments") or {}).get("query") or "").strip()
            if q:
                return q[:300]
    # Weak fallback: compress goal (should be rare with forced tool_call prompt).
    q = re.sub(
        r"^(gather evidence to help answer:\s*|find\s+|identify\s+|investigate\s+)",
        "",
        goal,
        flags=re.I,
    ).strip()
    return (q or goal)[:180] if goal else None


def _sub_first_search_messages(
    *,
    goal: str,
    question: str,
    search_state: dict[str, Any],
    tool_budget: int,
    multihop: bool,
) -> list[dict[str, str]]:
    context = {"question": question, "search_state": search_state}
    if multihop:
        user = (
            f"Goal: {goal}\n"
            f"SearchState: {json.dumps(search_state, ensure_ascii=False)}\n"
            f"Context: {json.dumps({'question': question}, ensure_ascii=False)}\n"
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


def _prior_evidence_from_episode(
    steps: list[dict[str, Any]], sub_step_index: int
) -> tuple[list[str], set[str]]:
    """Retrieval texts / docids from Sub tool_calls *before* this Sub step."""
    texts: list[str] = []
    docids: set[str] = set()
    for s in steps[:sub_step_index]:
        if s.get("role") != "sub":
            continue
        tcs = s.get("tool_calls") or []
        texts.extend(retrieval_texts_from_tool_calls(tcs))
        docids |= docids_from_tool_calls(tcs)
    return texts, docids


def _load_eval_index(eval_jsonl: Path) -> dict[str, dict[str, Any]]:
    by_qid: dict[str, dict[str, Any]] = {}
    if not eval_jsonl.exists():
        return by_qid
    with eval_jsonl.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            qid = str(r.get("query_id"))
            by_qid[qid] = r
    return by_qid


def extract_search_states(
    *,
    trajectory_dir: Path,
    eval_by_qid: dict[str, dict[str, Any]],
    holdout: set[str],
    n_states: int,
    prefer_failures: bool = True,
    first_sub_only: bool = True,
) -> list[dict[str, Any]]:
    """Pull real Sub decision points from logged episodes."""
    # Rank: holdout wrong first, then holdout, then train wrong, then train.
    candidates: list[tuple[int, dict[str, Any]]] = []
    for ep_path in sorted(trajectory_dir.glob("episode_*.json")):
        try:
            ep = json.loads(ep_path.read_text())
        except Exception:
            continue
        steps = ep.get("steps") or []
        # Link qid via eval index (trajectory_path) or question match later.
        qid = None
        gold = None
        question = None
        correct = None
        for r in eval_by_qid.values():
            tp = str(r.get("trajectory_path") or "")
            if tp.endswith(ep_path.name):
                qid = str(r.get("query_id"))
                gold = str(r.get("gold_answer") or "")
                correct = bool(r.get("correct"))
                break
        if qid is None:
            continue
        er = eval_by_qid.get(qid) or {}
        # question from first main obs
        for s in steps:
            if s.get("role") == "main":
                question = str((s.get("observation") or {}).get("question") or "")
                break
        if not question:
            continue
        if gold is None:
            gold = str(er.get("gold_answer") or "")
        if correct is None:
            correct = bool(er.get("correct"))

        sub_indices = [i for i, s in enumerate(steps) if s.get("role") == "sub"]
        if not sub_indices:
            continue
        chosen = [sub_indices[0]] if first_sub_only else sub_indices
        for si in chosen:
            s = steps[si]
            obs = s.get("observation") or {}
            goal_raw = str(obs.get("goal") or "")
            goal = clean_spawn_goal(goal_raw)
            if not goal:
                continue
            ctx = obs.get("context") or {}
            ss = ctx.get("search_state") or obs.get("search_state") or {}
            prior_texts, prior_docids = _prior_evidence_from_episode(steps, si)
            prior_vis = gold_in_retrieval_text(gold, prior_texts)
            tier = 3
            if qid in holdout and not correct:
                tier = 0
            elif qid in holdout:
                tier = 1
            elif not correct:
                tier = 2
            # Prefer goals that did not need heavy cleanup.
            dirty = 0 if goal_raw.strip() == goal else 1
            candidates.append(
                (
                    (tier, dirty),
                    {
                        "state_id": f"{qid}::sub{si}",
                        "query_id": qid,
                        "episode_path": str(ep_path),
                        "sub_step_index": si,
                        "question": question,
                        "gold_answer": gold,
                        "goal": goal,
                        "goal_raw": goal_raw[:500],
                        "search_state": ss,
                        "prior_docids": sorted(prior_docids),
                        "prior_answer_visible": bool(prior_vis),
                        "split": "holdout" if qid in holdout else "train",
                        "live_correct": bool(correct),
                        "task": {
                            "query_id": qid,
                            "question": question,
                            "answer": gold,
                        },
                    },
                )
            )

    candidates.sort(key=lambda x: (x[0][0], x[0][1], x[1]["query_id"], x[1]["sub_step_index"]))
    # De-dup by query_id keeping best tier first-sub
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for _, st in candidates:
        qid = st["query_id"]
        if qid in seen:
            continue
        seen.add(qid)
        out.append(st)
        if len(out) >= n_states:
            break
    return out


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    if denx <= 1e-12 or deny <= 1e-12:
        return None
    return num / (denx * deny)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    denx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    deny = math.sqrt(sum((b - my) ** 2 for b in ys))
    if denx <= 1e-12 or deny <= 1e-12:
        return None
    return num / (denx * deny)


def main_gold_logprob(
    *,
    dual: DualLoRAModel,
    main: MainAgent,
    question: str,
    reports: list[dict[str, Any]],
    search_state: dict[str, Any],
    gold: str,
) -> float | None:
    """Mean token logprob of forced Main ANSWER with gold span."""
    obs = {
        "question": question,
        "state": {"phase": "after_spawn", "spawned": len(reports)},
        "search_state": search_state,
        "reports": reports,
        "budget": 0,
    }
    messages = main.build_messages(obs)
    answer_obj = {"action": "ANSWER", "answer": gold}
    answer_text = json.dumps(answer_obj, ensure_ascii=False)
    # Chat-template tokenize prompt vs response like DualLoRA.generate
    tok = dual.tokenizer
    prompt = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    # Assistant continuation
    full = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": answer_text}],
        tokenize=False,
        add_generation_prompt=False,
    )
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(full_ids) <= len(prompt_ids):
        # Fallback: encode answer text alone as response
        response_ids = tok(answer_text, add_special_tokens=False)["input_ids"]
    else:
        response_ids = full_ids[len(prompt_ids) :]
    if not response_ids:
        return None
    dual.set_adapter("main")
    lps = compute_token_logprobs(
        dual.model, tok, list(prompt_ids), list(response_ids), dual.device
    )
    if lps.numel() == 0:
        return None
    return float(lps.mean().item())


def summarize(groups: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(groups)
    if n == 0:
        return {"n_groups": 0}

    n_unique_queries_ge2 = 0
    n_vis_var = 0
    n_any_vis = 0
    n_any_new_vis = 0
    pairwise_q_jac: list[float] = []
    arm_vis: list[float] = []
    arm_new: list[float] = []
    arm_gdoc: list[float] = []
    arm_em: list[float] = []
    arm_mlp: list[float] = []
    # within groups that vary on visibility: does best-vis arm win EM / logprob?
    vis_em_agree = 0
    vis_em_n = 0
    vis_lp_agree = 0
    vis_lp_n = 0
    xs_vis: list[float] = []
    ys_em: list[float] = []
    ys_lp: list[float] = []

    for g in groups:
        arms = g.get("arms") or []
        qs = [str(a.get("query") or "") for a in arms]
        uniq = len({normalize_answer(q) if q else f"__empty_{i}" for i, q in enumerate(qs)})
        if uniq >= 2:
            n_unique_queries_ge2 += 1
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                ti = set(normalize_answer(qs[i]).split())
                tj = set(normalize_answer(qs[j]).split())
                pairwise_q_jac.append(_jaccard(ti, tj))

        vis = [float(bool(a.get("answer_visible_512"))) for a in arms]
        newv = [float(bool(a.get("new_answer_visible"))) for a in arms]
        gdoc = [float(a.get("gold_doc_hit") or 0.0) for a in arms]
        if max(vis) - min(vis) > 0:
            n_vis_var += 1
        if any(vis):
            n_any_vis += 1
        if any(newv):
            n_any_new_vis += 1
        arm_vis.extend(vis)
        arm_new.extend(newv)
        arm_gdoc.extend(gdoc)

        ems = [a.get("em") for a in arms]
        lps = [a.get("main_gold_logprob") for a in arms]
        if all(x is not None for x in ems):
            emf = [float(x) for x in ems]
            arm_em.extend(emf)
            xs_vis.extend(vis)
            ys_em.extend(emf)
            if max(vis) - min(vis) > 0:
                vis_em_n += 1
                # arm with highest visibility should have >= mean EM of low-vis arms
                hi = [emf[i] for i, v in enumerate(vis) if v >= max(vis)]
                lo = [emf[i] for i, v in enumerate(vis) if v < max(vis)]
                if hi and lo and (sum(hi) / len(hi) >= sum(lo) / len(lo)):
                    vis_em_agree += 1
        if all(x is not None for x in lps):
            lpf = [float(x) for x in lps]
            arm_mlp.extend(lpf)
            if not ys_em:  # avoid double-count xs if em already filled
                pass
            xs_vis_lp = vis
            ys_lp.extend(lpf)
            if max(vis) - min(vis) > 0:
                vis_lp_n += 1
                hi = [lpf[i] for i, v in enumerate(vis) if v >= max(vis)]
                lo = [lpf[i] for i, v in enumerate(vis) if v < max(vis)]
                if hi and lo and (sum(hi) / len(hi) >= sum(lo) / len(lo)):
                    vis_lp_agree += 1

    # Fix correlation lists: rebuild cleanly
    xs_v, ys_e, ys_l = [], [], []
    for g in groups:
        arms = g.get("arms") or []
        for a in arms:
            v = float(bool(a.get("answer_visible_512")))
            if a.get("em") is not None:
                xs_v.append(v)
                ys_e.append(float(a["em"]))
            if a.get("main_gold_logprob") is not None:
                ys_l.append(float(a["main_gold_logprob"]))
    # separate for lp
    xs_v2, ys_l2 = [], []
    for g in groups:
        for a in g.get("arms") or []:
            if a.get("main_gold_logprob") is not None:
                xs_v2.append(float(bool(a.get("answer_visible_512"))))
                ys_l2.append(float(a["main_gold_logprob"]))

    frac_unique_ge2 = n_unique_queries_ge2 / n
    frac_vis_var = n_vis_var / n
    mean_q_jac = sum(pairwise_q_jac) / len(pairwise_q_jac) if pairwise_q_jac else None

    gates = {
        "diversity_unique_ge2": {
            "pass": frac_unique_ge2 >= 0.30,
            "value": frac_unique_ge2,
            "threshold": 0.30,
        },
        "diversity_mean_query_jaccard": {
            "pass": (mean_q_jac is not None and mean_q_jac < 0.85),
            "value": mean_q_jac,
            "threshold": 0.85,
        },
        "ranking_vis_variance": {
            "pass": frac_vis_var >= 0.15,
            "value": frac_vis_var,
            "threshold": 0.15,
        },
        "downstream_vis_em_agree": {
            "pass": (vis_em_n == 0) or (vis_em_agree / vis_em_n >= 0.55),
            "value": (vis_em_agree / vis_em_n) if vis_em_n else None,
            "n": vis_em_n,
            "threshold": 0.55,
            "note": "skipped if no downstream or no within-group vis variance",
        },
        "downstream_vis_logprob_agree": {
            "pass": (vis_lp_n == 0) or (vis_lp_agree / vis_lp_n >= 0.55),
            "value": (vis_lp_agree / vis_lp_n) if vis_lp_n else None,
            "n": vis_lp_n,
            "threshold": 0.55,
        },
    }
    hard = ["diversity_unique_ge2", "diversity_mean_query_jaccard", "ranking_vis_variance"]
    soft = ["downstream_vis_em_agree", "downstream_vis_logprob_agree"]
    go = all(gates[k]["pass"] for k in hard)
    # If downstream was requested and we have varying groups, soft gates also required
    downstream_ran = any(a.get("em") is not None for g in groups for a in (g.get("arms") or []))
    if downstream_ran and vis_em_n > 0:
        go = go and gates["downstream_vis_em_agree"]["pass"]

    return {
        "n_groups": n,
        "frac_groups_unique_queries_ge2": frac_unique_ge2,
        "frac_groups_answer_visible_variance": frac_vis_var,
        "frac_groups_any_answer_visible": n_any_vis / n,
        "frac_groups_any_new_answer_visible": n_any_new_vis / n,
        "mean_pairwise_query_token_jaccard": mean_q_jac,
        "mean_arm_answer_visible": sum(arm_vis) / len(arm_vis) if arm_vis else None,
        "mean_arm_new_answer_visible": sum(arm_new) / len(arm_new) if arm_new else None,
        "mean_arm_gdoc_aux": sum(arm_gdoc) / len(arm_gdoc) if arm_gdoc else None,
        "mean_arm_em": sum(arm_em) / len(arm_em) if arm_em else None,
        "mean_arm_main_gold_logprob": sum(arm_mlp) / len(arm_mlp) if arm_mlp else None,
        "spearman_visible_vs_em": _spearman(xs_v, ys_e) if ys_e else None,
        "pearson_visible_vs_em": _pearson(xs_v, ys_e) if ys_e else None,
        "spearman_visible_vs_main_logprob": _spearman(xs_v2, ys_l2) if ys_l2 else None,
        "pearson_visible_vs_main_logprob": _pearson(xs_v2, ys_l2) if ys_l2 else None,
        "gates": gates,
        "go_for_process_grpo_update": go,
        "hard_gates": hard,
        "soft_gates": soft,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "audit_query_cfgroup_signal.yaml",
    )
    ap.add_argument("--split", type=Path, default=ROOT / "data" / "bc" / "split_ids.json")
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--sub-temperature", type=float, default=0.8)
    ap.add_argument("--tool-budget", type=int, default=4)
    ap.add_argument(
        "--with-downstream",
        action="store_true",
        help="Generate report + Main gold logprob + free EM per arm",
    )
    ap.add_argument("--limit", type=int, default=0, help="Override n-states (smoke)")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "audit_query_cfgroup_signal.jsonl",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs" / "audit_query_cfgroup_signal_summary.json",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--states-cache", type=Path, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    split = load_or_create_split(
        ROOT / cfg.get("decrypted_jsonl", "data/browsecomp_plus_decrypted.jsonl"),
        args.split,
    )
    holdout = {str(x) for x in split["holdout_ids"]}

    traj_dir = ROOT / cfg["trajectory_dir"]
    eval_jsonl = ROOT / cfg["eval_jsonl"]
    eval_by_qid = _load_eval_index(eval_jsonl)
    n_states = int(args.limit or args.n_states)

    if args.states_cache and args.states_cache.exists():
        states = json.loads(args.states_cache.read_text())
        print(f"[audit] loaded states cache n={len(states)} from {args.states_cache}")
        if len(states) < n_states:
            print(
                f"[audit] cache has {len(states)} < requested {n_states}; re-extracting"
            )
            states = []
    else:
        states = []

    if not states:
        states = extract_search_states(
            trajectory_dir=traj_dir,
            eval_by_qid=eval_by_qid,
            holdout=holdout,
            n_states=max(n_states, int(args.n_states)),
        )
        cache_path = args.states_cache or (
            ROOT / "outputs" / "audit_query_cfgroup_states.json"
        )
        # Only overwrite cache when extracting the full requested pool.
        if len(states) >= int(args.n_states):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(states, ensure_ascii=False, indent=2))
            print(f"[audit] extracted states n={len(states)} → {cache_path}")
        else:
            print(f"[audit] extracted states n={len(states)} (cache not written)")

    states = states[:n_states]
    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    done.add(str(json.loads(line).get("state_id")))
                except Exception:
                    continue
        print(f"[audit] resume skip={len(done)}")

    pending = [s for s in states if s["state_id"] not in done]
    print(
        f"[audit] pending={len(pending)} K={args.group_size} "
        f"downstream={args.with_downstream} snip={cfg.get('snippet_max_tokens', 512)}"
    )

    model_path = _resolve_model(cfg)
    dual = DualLoRAModel(
        model_path=model_path,
        device=cfg.get("device", "cuda:0"),
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    dual.load_adapter("main", ROOT / cfg["main_adapter"])
    dual.load_adapter("sub", ROOT / cfg["sub_adapter"])

    tools = BrowseCompPlusTools.from_bm25(
        index_path=ROOT / cfg["index_path"],
        browsecomp_plus_root=ROOT
        / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
        include_get_document=False,
        auto_append_documents=0,
    )
    print(f"[audit] model={model_path} tools.snip={tools.snippet_max_tokens}")

    def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
        return dual.generate(
            role, messages, max_new_tokens=max_new_tokens, temperature=temperature
        )

    main_agent = MainAgent(
        generate_fn=generate_fn,
        max_new_tokens=int(cfg.get("main_max_new_tokens", 256)),
        temperature=0.0,
    )
    sub_agent = SubAgent(
        generate_fn=generate_fn,
        tools=tools,
        max_turns=2,
        max_new_tokens=int(cfg.get("sub_max_new_tokens", 384)),
        temperature=0.2,
        multihop=bool(cfg.get("multihop_search", True)),
        enforce_query_guards=bool(cfg.get("enforce_query_guards", True)),
    )
    evaluator = BrowseCompPlusEvaluator()
    multihop = bool(cfg.get("multihop_search", True))
    enforce_guards = bool(cfg.get("enforce_query_guards", True))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and args.out.exists() else "w"
    groups_all: list[dict[str, Any]] = []
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                try:
                    groups_all.append(json.loads(line))
                except Exception:
                    continue

    t0 = time.time()
    with args.out.open(mode, encoding="utf-8") as fout:
        for gi, st in enumerate(pending, 1):
            gold = st["gold_answer"]
            goal = st["goal"]
            question = st["question"]
            ss = st["search_state"]
            prior_docids = set(st.get("prior_docids") or [])
            prior_vis = bool(st.get("prior_answer_visible"))
            task = {
                "query_id": st["query_id"],
                "question": question,
                "answer": gold,
            }
            # Enrich gold docs from decrypted if available via eval row only (gdoc aux)

            messages = _sub_first_search_messages(
                goal=goal,
                question=question,
                search_state=ss,
                tool_budget=args.tool_budget,
                multihop=multihop,
            )

            arms: list[dict[str, Any]] = []
            queries: list[str] = []
            for k in range(args.group_size):
                gen = generate_fn(
                    "sub",
                    messages,
                    max_new_tokens=int(cfg.get("sub_max_new_tokens", 384)),
                    temperature=float(args.sub_temperature),
                )
                raw = gen.get("text") or ""
                q = _extract_search_query(raw, goal)
                if q and enforce_guards:
                    q2, _ = enforce_query_policy(
                        q, goal=goal, search_state=ss, question=question
                    )
                    q = q2 or q
                if not q:
                    q = f"__empty_query_{k}"
                queries.append(q)

                result = tools.search(q)
                tc = {
                    "name": "search",
                    "args": {"query": q},
                    "result_summary": (result.content or "")[:800],
                    "metadata": result.metadata,
                }
                m = evidence_score(
                    gold=gold, tool_calls=[tc], report=None, task=task
                )
                docids = docids_from_tool_calls([tc])
                vis = bool(m["answer_in_snippets"])
                new_vis = bool(vis and not prior_vis)
                arm: dict[str, Any] = {
                    "k": k,
                    "query": q,
                    "answer_visible_512": vis,
                    "new_answer_visible": new_vis,
                    "gold_doc_hit": float(m["gold_doc_hit"]),  # aux
                    "docids": sorted(docids),
                    "dup_jaccard_vs_prior": _jaccard(docids, prior_docids),
                    "n_results": len((result.metadata or {}).get("results") or []),
                    "em": None,
                    "main_gold_logprob": None,
                    "answer_in_report": None,
                    "final_answer": None,
                }

                if args.with_downstream:
                    # One-shot: feed search obs then force report generation path
                    # via SubAgent._gen_report after injecting tool result.
                    report_msgs = list(messages) + [
                        {
                            "role": "assistant",
                            "content": (
                                "<tool_call>"
                                + json.dumps(
                                    {"name": "search", "arguments": {"query": q}},
                                    ensure_ascii=False,
                                )
                                + "</tool_call>"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"[tool:search] {result.content or ''}",
                        },
                        {
                            "role": "user",
                            "content": (
                                "Now output ONLY one JSON report object "
                                '(keys: claims, evidence, sources). No tool calls.'
                            ),
                        },
                    ]
                    report_text, _ = sub_agent._gen_report(report_msgs)
                    report = parse_sub_report(report_text).to_dict()
                    m2 = evidence_score(
                        gold=gold, tool_calls=[tc], report=report, task=task
                    )
                    arm["answer_in_report"] = bool(m2["answer_in_report"])
                    reports = [
                        {
                            "agent_id": "sub_cf",
                            "goal": goal,
                            "report": report,
                            "search_state": ss,
                        }
                    ]
                    # Free Main ANSWER
                    obs = {
                        "question": question,
                        "state": {"phase": "after_spawn", "spawned": 1},
                        "search_state": ss,
                        "reports": reports,
                        "budget": 0,
                    }
                    action, _ = main_agent.act(obs)
                    final = (
                        str(action.answer or "")
                        if isinstance(action, ActionAnswer)
                        else ""
                    )
                    arm["final_answer"] = final
                    ev = evaluator.evaluate(question, final, gold)
                    arm["em"] = float(
                        1.0 if getattr(ev, "is_correct", False) else 0.0
                    )
                    lp = main_gold_logprob(
                        dual=dual,
                        main=main_agent,
                        question=question,
                        reports=reports,
                        search_state=ss,
                        gold=gold,
                    )
                    arm["main_gold_logprob"] = lp

                arms.append(arm)

            # peer dups
            for i, a in enumerate(arms):
                peers = []
                di = set(a["docids"])
                for j, b in enumerate(arms):
                    if i == j:
                        continue
                    peers.append(_jaccard(di, set(b["docids"])))
                a["mean_dup_jaccard_vs_peers"] = (
                    sum(peers) / len(peers) if peers else 0.0
                )

            group = {
                "state_id": st["state_id"],
                "query_id": st["query_id"],
                "split": st["split"],
                "live_correct": st["live_correct"],
                "goal": goal,
                "gold_answer": gold,
                "prior_answer_visible": prior_vis,
                "n_prior_docids": len(prior_docids),
                "arms": arms,
                "group_stats": {
                    "n_unique_queries": len({a["query"] for a in arms}),
                    "any_answer_visible": any(a["answer_visible_512"] for a in arms),
                    "var_answer_visible": float(
                        max(a["answer_visible_512"] for a in arms)
                        != min(a["answer_visible_512"] for a in arms)
                    ),
                    "any_new_answer_visible": any(
                        a["new_answer_visible"] for a in arms
                    ),
                    "mean_peer_dup": sum(
                        a["mean_dup_jaccard_vs_peers"] for a in arms
                    )
                    / len(arms),
                },
            }
            fout.write(json.dumps(group, ensure_ascii=False) + "\n")
            fout.flush()
            groups_all.append(group)
            print(
                f"[{gi}/{len(pending)}] qid={st['query_id']} "
                f"uniqQ={group['group_stats']['n_unique_queries']} "
                f"visVar={group['group_stats']['var_answer_visible']} "
                f"anyVis={group['group_stats']['any_answer_visible']} "
                f"sec={time.time() - t0:.0f}",
                flush=True,
            )

    summary = summarize(groups_all)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    summary["config"] = {
        "n_states": n_states,
        "group_size": args.group_size,
        "sub_temperature": args.sub_temperature,
        "with_downstream": args.with_downstream,
        "snippet_max_tokens": int(cfg.get("snippet_max_tokens", 512)),
        "top_k": int(cfg.get("top_k", 5)),
        "main_adapter": cfg.get("main_adapter"),
        "sub_adapter": cfg.get("sub_adapter"),
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "AUDIT_GO"
        if summary.get("go_for_process_grpo_update")
        else "AUDIT_NO_GO",
        flush=True,
    )


if __name__ == "__main__":
    main()
