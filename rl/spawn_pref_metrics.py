"""Shared metrics for SPAWN preference labels and passage ablations."""

from __future__ import annotations

from typing import Any

from rl.reward import (
    docids_from_tool_calls,
    gold_doc_ids_from_task,
    gold_in_retrieval_text,
    retrieval_texts_from_tool_calls,
)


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


def evidence_score(
    *,
    gold: str,
    tool_calls: list[dict[str, Any]],
    report: dict[str, Any] | None,
    task: dict[str, Any],
) -> dict[str, Any]:
    """Score a Sub execution for SPAWN preference labeling."""
    snips = retrieval_texts_from_tool_calls(tool_calls)
    rtexts = report_texts(report)
    ans_snip = gold_in_retrieval_text(gold, snips)
    ans_rep = gold_in_retrieval_text(gold, rtexts)
    gold_ids = gold_doc_ids_from_task(task)
    retrieved = docids_from_tool_calls(tool_calls)
    gdoc = bool(gold_ids & retrieved)
    # Prefer answer-bearing evidence over bare docid hit.
    score = (
        4 * int(ans_snip)
        + 2 * int(ans_rep)
        + 1 * int(gdoc)
    )
    return {
        "answer_in_snippets": bool(ans_snip),
        "answer_in_report": bool(ans_rep),
        "gold_doc_hit": float(gdoc),
        "retrieved_gold_docids": sorted(gold_ids & retrieved),
        "n_search": sum(1 for tc in tool_calls if (tc.get("name") or "") == "search"),
        "score": int(score),
        "has_answerable_evidence": bool(ans_snip or ans_rep),
    }


def spawn_action_json(goal: str, budget: str | int = "4") -> dict[str, Any]:
    return {"action": "SPAWN", "jobs": [{"goal": str(goal), "budget": str(budget)}]}
