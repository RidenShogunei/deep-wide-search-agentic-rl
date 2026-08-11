#!/usr/bin/env python3
"""Build multi-hop Sub SFT demos from official BrowseComp-Plus runs.

Unlike ``convert_runs_to_sub_sft.py`` (short constraint-paraphrase chunks), this
keeps longer search chains and prefers trajectories that show a hop:

  constraint queries → entity-bearing queries (tokens/names not in the question)

Each demo carries an explicit SearchState in the user turn so BC matches the
runtime wrapper protocol.

Example:
  python bc/convert_runs_to_multihop_sub_sft.py \\
    --runs data/decrypted_run_files/bm25/gpt5.jsonl \\
    --out data/bc/sub_sft_multihop.jsonl --n 128 --train-split-only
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

from bc.convert_runs_to_sub_sft import (  # noqa: E402
    _build_report,
    _format_search_obs,
    _parse_args_blob,
    _parse_search_hits,
    load_questions,
)
from bc.splits import load_or_create_split, message_blob_has_answer  # noqa: E402
from multi_agent.schemas import SUB_SYSTEM_PROMPT_MULTIHOP  # noqa: E402
from multi_agent.search_state import (  # noqa: E402
    empty_search_state,
    is_entity_query,
    novel_token_fraction,
)


def _goal_multihop(question: str, focus: str | None = None) -> str:
    q = re.sub(r"\s+", " ", (question or "").strip())
    if len(q) > 140:
        q = q[:137].rstrip() + "..."
    base = (
        "Multi-hop search: first retrieve with sharp constraints, "
        "extract candidate entities from snippets, then search those entities. "
        f"Question: {q or 'the assigned research question'}"
    )
    if focus:
        return f"{base} | Focus: {focus[:120]}"
    return base


def _extract_searches(result_steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for s in result_steps or []:
        if s.get("type") != "tool_call":
            continue
        if (s.get("tool_name") or "") != "search":
            continue
        args = _parse_args_blob(s.get("arguments"))
        q = str(args.get("query") or args.get("q") or "").strip()
        if not q:
            continue
        out.append(s)
    return out


def _find_hop_index(queries: list[str], question: str) -> int | None:
    """Index of first entity-bearing query after at least one explore query."""
    for i, q in enumerate(queries):
        if i == 0:
            continue
        if is_entity_query(q, question):
            return i
    return None


def chain_to_multihop_demo(
    *,
    query_id: str,
    question: str,
    searches: list[dict[str, Any]],
    tool_budget: int = 6,
    require_hop: bool = True,
) -> dict[str, Any] | None:
    queries: list[str] = []
    for step in searches:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or "").strip()
        if q:
            queries.append(q)
    if len(queries) < 2:
        return None

    hop_i = _find_hop_index(queries, question)
    if require_hop and hop_i is None:
        return None

    # Keep a window ending at / around the hop so BC sees explore → entity.
    if hop_i is not None:
        start = max(0, hop_i - 2)
        end = min(len(searches), start + tool_budget)
        # ensure hop included
        if hop_i >= end:
            end = min(len(searches), hop_i + 1)
            start = max(0, end - tool_budget)
        window = searches[start:end]
    else:
        window = searches[:tool_budget]

    window_queries: list[str] = []
    all_hits: list[dict[str, Any]] = []
    turns: list[dict[str, str]] = []
    state = empty_search_state(question)
    state["phase"] = "explore"

    for step in window:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or "").strip()
        if not q:
            continue
        window_queries.append(q)
        hits = _parse_search_hits(step.get("output"))
        all_hits.extend(hits)

        if is_entity_query(q, question):
            state["phase"] = "entity"
            # crude: take novel proper-ish tokens as hypotheses
            q_toks = set(re.findall(r"[a-z0-9]{4,}", q.lower()))
            qn = set(re.findall(r"[a-z0-9]{4,}", question.lower()))
            novel = sorted(q_toks - qn)
            for tok in novel[:3]:
                if tok not in {h.lower() for h in state["hypotheses"]}:
                    # restore a display form from query if possible
                    m = re.search(rf"\b({re.escape(tok)})\b", q, flags=re.I)
                    state["hypotheses"].append(m.group(1) if m else tok)
            state["hypotheses"] = state["hypotheses"][:5]

        turns.append(
            {
                "role": "assistant",
                "content": (
                    f'<tool_call>{{"name":"search","arguments":{{"query":{json.dumps(q, ensure_ascii=False)}}}}}</tool_call>'
                ),
            }
        )
        obs = _format_search_obs(hits)
        # Mirror runtime: remind state after each tool result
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
        turns.append({"role": "user", "content": obs})

    if len(window_queries) < 2:
        return None

    focus = None
    if state["hypotheses"]:
        focus = "Verify / expand: " + ", ".join(state["hypotheses"][:3])
    goal = _goal_multihop(question, focus=focus)
    report = _build_report(all_hits, question)
    # Keep factual claims only (do not inject "Candidate entity..." chrome —
    # Main was copying that phrasing as the final answer).

    init_state = empty_search_state(question)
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
    messages = [
        {"role": "system", "content": SUB_SYSTEM_PROMPT_MULTIHOP},
        {"role": "user", "content": user0},
        *turns,
        {
            "role": "user",
            "content": "Budget exhausted. Output ONLY the JSON report now (no <tool_call>).",
        },
        {"role": "assistant", "content": json.dumps(report, ensure_ascii=False)},
    ]

    # novelty trend: later queries should add novel tokens (hop signal)
    nov = [novel_token_fraction(q, question) for q in window_queries]
    return {
        "query_id": query_id,
        "tag": "multihop_sub",
        "goal": goal,
        "source": "browsecomp_plus_runs_multihop",
        "hop_index": hop_i,
        "n_searches": len(window_queries),
        "novel_fracs": nov,
        "hypotheses": list(state["hypotheses"]),
        "messages": messages,
    }


def convert_multihop(
    runs_path: Path,
    questions: dict[str, dict[str, Any]],
    *,
    allowed_ids: set[str] | None = None,
    n: int | None = None,
    tool_budget: int = 6,
    require_hop: bool = True,
    only_completed: bool = True,
    drop_answer_leak: bool = True,
    max_searches_keep: int = 16,
) -> list[dict[str, Any]]:
    demos: list[dict[str, Any]] = []
    seen = 0
    n_skip_no_hop = 0
    n_leak = 0
    with runs_path.open("r", encoding="utf-8") as f:
        for line in f:
            if n is not None and seen >= n:
                break
            row = json.loads(line)
            if only_completed and row.get("status") not in {None, "completed"}:
                continue
            qid = str(row.get("query_id"))
            if allowed_ids is not None and qid not in allowed_ids:
                continue
            qrow = questions.get(qid) or {}
            question = qrow.get("query") or qrow.get("question") or ""
            answer = str(qrow.get("answer") or "")
            if not question:
                continue
            searches = _extract_searches(row.get("result") or [])[:max_searches_keep]
            if len(searches) < 2:
                continue
            demo = chain_to_multihop_demo(
                query_id=qid,
                question=question,
                searches=searches,
                tool_budget=tool_budget,
                require_hop=require_hop,
            )
            if not demo:
                n_skip_no_hop += 1
                continue
            seen += 1
            if drop_answer_leak and message_blob_has_answer(demo["messages"], answer):
                n_leak += 1
                continue
            demos.append(demo)
    convert_multihop.last_stats = {  # type: ignore[attr-defined]
        "seen_ok": seen,
        "skip_no_hop": n_skip_no_hop,
        "drop_leak": n_leak,
        "n_demos": len(demos),
    }
    return demos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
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
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "sub_sft_multihop.jsonl",
    )
    ap.add_argument("--n", type=int, default=128, help="Max source queries to scan")
    ap.add_argument("--tool-budget", type=int, default=6)
    ap.add_argument(
        "--allow-no-hop",
        action="store_true",
        help="Keep chains even without detected entity hop",
    )
    ap.add_argument(
        "--train-split-only",
        action="store_true",
        help="Only use train split ids from data/bc/split_ids.json",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    args = ap.parse_args()

    questions = load_questions(args.data)
    allowed = None
    if args.train_split_only:
        split = load_or_create_split(args.data, args.split)
        allowed = set(split["train_ids"])

    # HF tokenizer may be needed for snippet truncation in converter
    import os

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    demos = convert_multihop(
        args.runs,
        questions,
        allowed_ids=allowed,
        n=args.n,
        tool_budget=args.tool_budget,
        require_hop=not args.allow_no_hop,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d in demos:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    stats = getattr(convert_multihop, "last_stats", {})
    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    # quick quality
    if demos:
        hops = sum(1 for d in demos if d.get("hop_index") is not None)
        mean_nov = sum(
            sum(d.get("novel_fracs") or [0]) / max(1, len(d.get("novel_fracs") or [1]))
            for d in demos
        ) / len(demos)
        print(f"MULTIHOP_SFT_OK demos={len(demos)} with_hop={hops} mean_novel_frac={mean_nov:.2f}")


if __name__ == "__main__":
    main()
