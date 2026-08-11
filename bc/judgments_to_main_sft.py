#!/usr/bin/env python3
"""Convert parallel judgments + single-agent runs → Main Planner SFT jsonl.

Pipeline:
  official serial searches
    → Minimax dependency / parallel_groups
    → Main SPAWN (multi jobs) (+ optional staged SPAWN)
    → Main ANSWER (gold; train split only)

Example:
  python bc/judgments_to_main_sft.py \\
    --judgments data/bc/parallel_judgments.jsonl \\
    --out data/bc/main_sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_agent.schemas import MAIN_SYSTEM_PROMPT
from multi_agent.search_state import empty_search_state, hypotheses_from_report
from bc.snippet_clean import claim_from_snippet, evidence_from_snippet


def _snippet(text: str, n: int = 220) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:n]


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _parse_hits(output: Any) -> list[dict[str, str]]:
    data = output
    if isinstance(output, str):
        try:
            data = json.loads(output)
        except Exception:
            return [{"docid": "unknown", "snippet": _snippet(output, 200)}]
    if isinstance(data, dict):
        data = data.get("results") or data.get("hits") or [data]
    if not isinstance(data, list):
        return []
    hits = []
    for item in data[:3]:
        if not isinstance(item, dict):
            continue
        docid = str(item.get("docid") or item.get("id") or "unknown")
        snip = item.get("snippet") or item.get("text") or ""
        hits.append({"docid": docid, "snippet": _snippet(str(snip), 260)})
    return hits


def load_runs_index(runs_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with runs_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[str(row.get("query_id"))] = row
    return out


def load_questions(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[str(r["query_id"])] = r
    return out


def extract_search_steps(row: dict[str, Any]) -> list[dict[str, Any]]:
    steps = []
    for step in row.get("result") or []:
        if step.get("type") == "tool_call" and step.get("tool_name") == "search":
            args = _parse_args(step.get("arguments"))
            q = str(args.get("query") or "").strip()
            hits = _parse_hits(step.get("output"))
            steps.append({"query": q, "hits": hits})
    return steps


def report_from_indices(
    search_steps: list[dict[str, Any]],
    indices: list[int],
    goal: str,
    agent_id: str,
) -> dict[str, Any]:
    claims, evidence, sources = [], [], []
    for idx in indices:
        if idx < 0 or idx >= len(search_steps):
            continue
        for h in search_steps[idx]["hits"]:
            snip = h.get("snippet") or ""
            c = claim_from_snippet(str(snip), 120)
            e = evidence_from_snippet(str(snip), 200)
            if c:
                claims.append(c)
            if e:
                evidence.append(e)
            if h.get("docid") and h["docid"] != "unknown":
                sources.append(h["docid"])
    sources = list(dict.fromkeys(sources))[:6]
    # dedupe claims
    seen = set()
    claims_u = []
    for c in claims:
        k = c.lower()
        if k in seen:
            continue
        seen.add(k)
        claims_u.append(c)
    claims = claims_u[:3]
    evidence = list(dict.fromkeys(evidence))[:3]
    if not claims:
        claims = ["No clear factual finding in the retrieved snippets yet."]
        evidence = claims[:]
    return {
        "agent_id": agent_id,
        "goal": goal,
        "report": {
            "claims": claims,
            "evidence": evidence,
            "sources": sources,
        },
    }


def main_chat(obs: dict[str, Any], action: dict[str, Any], query_id: str, tag: str) -> dict[str, Any]:
    user = (
        "Current planner observation (JSON):\n"
        + json.dumps(obs, ensure_ascii=False, indent=2)
        + "\n\nUse SearchState (unknown_constraints / hypotheses). "
        "SPAWN focused multi-hop goals or ANSWER. Output one JSON object only."
    )
    return {
        "query_id": query_id,
        "tag": tag,
        "source": "runs_parallel_judge",
        "messages": [
            {"role": "system", "content": MAIN_SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
        ],
    }


def judgment_to_main_demos(
    *,
    query_id: str,
    question: str,
    answer: str,
    judgment: dict[str, Any],
    search_steps: list[dict[str, Any]],
    min_confidence: float = 0.6,
    include_answer: bool = True,
) -> list[dict[str, Any]]:
    if not judgment.get("parallelizable"):
        return []
    try:
        conf = float(judgment.get("confidence") or 0)
    except Exception:
        conf = 0.0
    if conf < min_confidence:
        return []

    subgoals = {str(g.get("id")): g for g in (judgment.get("subgoals") or []) if g.get("id")}
    groups = judgment.get("parallel_groups") or []
    if not groups:
        # fallback: one group of all subgoals
        groups = [list(subgoals.keys())] if subgoals else []
    if not groups:
        return []

    demos: list[dict[str, Any]] = []
    accumulated_reports: list[dict[str, Any]] = []
    budget = 8
    spawned = 0
    search_state = empty_search_state(question)

    for gi, group in enumerate(groups):
        jobs = []
        new_reports = []
        for jid in group:
            g = subgoals.get(str(jid)) or {}
            desc = str(g.get("description") or f"Investigate subgoal {jid}")
            idxs = [int(x) for x in (g.get("search_indices") or []) if str(x).lstrip("-").isdigit()]
            # if no indices, try match description to search queries
            if not idxs and search_steps:
                idxs = [min(gi, len(search_steps) - 1)]
            goal = desc[:200]
            jobs.append({"goal": goal, "budget": "4"})
            agent_id = f"sub_{spawned}"
            spawned += 1
            new_reports.append(
                report_from_indices(search_steps, idxs, goal, agent_id)
            )

        if not jobs:
            continue

        obs = {
            "question": question,
            "state": {"phase": "init" if gi == 0 else "after_spawn", "spawned": spawned - len(jobs)},
            "search_state": search_state,
            "reports": accumulated_reports,
            "budget": budget,
        }
        action = {"action": "SPAWN", "jobs": jobs}
        demos.append(main_chat(obs, action, query_id, tag=f"spawn_stage_{gi}"))

        accumulated_reports = accumulated_reports + new_reports
        for rep in new_reports:
            search_state = dict(search_state)
            for h in hypotheses_from_report(rep.get("report") or {}):
                if h not in search_state.get("hypotheses", []):
                    search_state.setdefault("hypotheses", []).append(h)
            search_state["hypotheses"] = search_state.get("hypotheses", [])[:5]
            if search_state["hypotheses"]:
                search_state["phase"] = "entity"
        budget = max(0, budget - len(jobs))

    if include_answer and answer is not None:
        obs = {
            "question": question,
            "state": {"phase": "after_spawn", "spawned": spawned},
            "search_state": search_state,
            "reports": accumulated_reports,
            "budget": budget,
        }
        action = {"action": "ANSWER", "answer": answer}
        demos.append(main_chat(obs, action, query_id, tag="answer"))

    return demos


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--judgments",
        type=Path,
        default=ROOT / "data" / "bc" / "parallel_judgments.jsonl",
    )
    ap.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "data" / "decrypted_run_files" / "bm25" / "gpt5.jsonl",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "main_sft.jsonl",
    )
    ap.add_argument("--min-confidence", type=float, default=0.6)
    ap.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Dangerous: include holdout ids",
    )
    args = ap.parse_args()

    from bc.splits import load_or_create_split

    if not args.judgments.exists():
        raise SystemExit(f"Missing judgments: {args.judgments}")

    split = load_or_create_split(args.data, args.split)
    allowed = set(split["train_ids"])
    if args.allow_holdout:
        allowed |= set(split["holdout_ids"])
    hold = set(split["holdout_ids"])

    questions = load_questions(args.data)
    runs = load_runs_index(args.runs)

    demos: list[dict[str, Any]] = []
    n_used = n_skip = 0
    used_qids: set[str] = set()

    with args.judgments.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "judgment" not in row:
                n_skip += 1
                continue
            qid = str(row.get("query_id"))
            if qid not in allowed:
                n_skip += 1
                continue
            qrow = questions.get(qid) or {}
            run = runs.get(qid)
            if not run:
                n_skip += 1
                continue
            search_steps = extract_search_steps(run)
            made = judgment_to_main_demos(
                query_id=qid,
                question=qrow.get("query") or "",
                answer=str(qrow.get("answer") or ""),
                judgment=row["judgment"],
                search_steps=search_steps,
                min_confidence=args.min_confidence,
                include_answer=True,
            )
            if not made:
                n_skip += 1
                continue
            demos.extend(made)
            used_qids.add(qid)
            n_used += 1

    if used_qids & hold and not args.allow_holdout:
        raise SystemExit("BUG: holdout ids in Main SFT")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d in demos:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_spawn = sum(1 for d in demos if d.get("tag", "").startswith("spawn"))
    n_ans = sum(1 for d in demos if d.get("tag") == "answer")
    print(
        {
            "out": str(args.out),
            "n_queries_used": n_used,
            "n_demos": len(demos),
            "n_spawn_demos": n_spawn,
            "n_answer_demos": n_ans,
            "n_skipped": n_skip,
            "holdout_overlap": len(used_qids & hold),
        }
    )
    print("MAIN_SFT_FROM_JUDGE_OK")


if __name__ == "__main__":
    main()
