"""Leakage and protocol auditor for native Main–Sub trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _contains(hay: str, needle: str, *, min_len: int = 3) -> bool:
    n = (needle or "").strip()
    if len(n) < min_len:
        return False
    return n.lower() in (hay or "").lower()


def _doc_ids(docs: Any) -> set[str]:
    out: set[str] = set()
    if not docs:
        return out
    if isinstance(docs, dict):
        docs = [docs]
    for d in docs:
        if isinstance(d, dict):
            for k in ("docid", "id", "doc_id"):
                if d.get(k) is not None:
                    out.add(str(d[k]))
                    break
        elif isinstance(d, str):
            out.add(d)
    return out


def _titles(docs: Any) -> set[str]:
    out: set[str] = set()
    if not docs:
        return out
    if isinstance(docs, dict):
        docs = [docs]
    for d in docs:
        if isinstance(d, dict) and d.get("title"):
            t = str(d["title"]).strip()
            if len(t) >= 5:
                out.add(t)
    return out


def _first_inputs_before_tools(events: list[dict[str, Any]]) -> dict[str, str]:
    """Model-visible inputs before any tool_result (true pre-retrieval boundary)."""
    main_parts: list[str] = []
    sub_parts: list[str] = []
    seen_tool = False
    question = ""
    for e in events:
        et = e.get("event_type")
        if et == "tool_result":
            seen_tool = True
        if seen_tool:
            # After first tool, skip further input scan for docid pre-injection.
            # Still allow collecting the initial question from first main_input.
            continue
        payload = e.get("payload") or {}
        if et == "main_input":
            obs = payload.get("observation") or {}
            if not question:
                question = str(obs.get("question") or "")
            # Only the initial planner view (reports should be empty).
            main_parts.append(json.dumps(obs, ensure_ascii=False))
        if et == "sub_input":
            obs = payload.get("observation") or {}
            # Only first sub step before tools (search_history empty).
            hist = obs.get("search_history") or []
            if hist:
                continue
            sub_parts.append(json.dumps(obs, ensure_ascii=False))
    return {
        "main": "\n".join(main_parts),
        "sub": "\n".join(sub_parts),
        "question": question,
    }


def audit_episode(
    raw_path: str | Path,
    labels_path: str | Path | None = None,
) -> dict[str, Any]:
    raw_path = Path(raw_path)
    events: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))

    if labels_path is None:
        labels_path = raw_path.with_name(
            raw_path.name.replace(".raw.jsonl", ".labels.json")
        )
    labels: dict[str, Any] = {}
    if Path(labels_path).exists():
        labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))

    answer = str(labels.get("answer") or "")
    gold_docs = labels.get("gold_docs")
    gold_ids = _doc_ids(gold_docs)
    gold_titles = _titles(gold_docs)

    pre = _first_inputs_before_tools(events)
    main_in = pre["main"]
    sub_in = pre["sub"]
    question = pre["question"]
    pretool = main_in + "\n" + sub_in

    checks: dict[str, Any] = {}

    # Answer string in inputs is only a leak if it was not already in the question.
    answer_in_q = _contains(question, answer)
    checks["answer_in_main_input"] = _contains(main_in, answer) and not answer_in_q
    checks["answer_in_sub_input"] = _contains(sub_in, answer) and not answer_in_q

    # Gold titles: ignore if title already appears in the question text.
    checks["gold_title_in_main_input"] = any(
        _contains(main_in, t) and not _contains(question, t) for t in gold_titles
    )
    checks["gold_title_in_sub_input"] = any(
        _contains(sub_in, t) and not _contains(question, t) for t in gold_titles
    )

    checks["gold_docid_in_pretool_input"] = any(
        gid and gid in pretool and gid not in question for gid in gold_ids
    )

    # Structural label keys must never appear in model-visible prompts.
    all_inputs = []
    for e in events:
        if e.get("event_type") in {
            "main_input",
            "sub_input",
            "sub_tool_feedback",
            "main_received_report",
        }:
            all_inputs.append(json.dumps(e.get("payload") or {}, ensure_ascii=False))
    blob = "\n".join(all_inputs)
    checks["evidence_label_in_prompt"] = (
        "evidence_docs" in blob
        or "gold_docs" in blob
        or '"gold_answer"' in blob
        or "labels.json" in blob
    )

    checks["sub_saw_main_reports_field"] = any(
        '"reports"' in json.dumps((e.get("payload") or {}).get("observation") or {})
        for e in events
        if e.get("event_type") == "sub_input"
    )

    report_events = [e for e in events if e.get("event_type") == "sub_report"]
    recv_events = [e for e in events if e.get("event_type") == "main_received_report"]
    main_after = [
        e
        for e in events
        if e.get("event_type") in {"main_decision", "main_output"}
        and e.get("role") == "main"
    ]
    checks["report_from_sub_session"] = (
        all(e.get("role") == "sub" for e in report_events) if report_events else True
    )
    if report_events and recv_events:
        t_recv = recv_events[0].get("ts") or 0
        checks["main_consumed_report"] = any(
            (e.get("ts") or 0) > t_recv for e in main_after
        )
    else:
        checks["main_consumed_report"] = True

    rewrite = False
    pending_query = None
    for e in events:
        if e.get("event_type") == "sub_search_decision":
            pending_query = (e.get("payload") or {}).get("query")
        if e.get("event_type") == "tool_call" and pending_query is not None:
            args = (e.get("payload") or {}).get("arguments") or {}
            q = str(args.get("query") or "")
            if pending_query and q != str(pending_query):
                rewrite = True
            pending_query = None
    checks["posthoc_query_rewrite"] = rewrite

    main_sids = {
        e.get("session_id")
        for e in events
        if e.get("role") == "main" and e.get("session_id")
    }
    sub_sids = {
        e.get("session_id")
        for e in events
        if e.get("role") == "sub" and e.get("session_id")
    }
    checks["session_ids_isolated"] = main_sids.isdisjoint(sub_sids)

    leak_keys = [
        "answer_in_main_input",
        "answer_in_sub_input",
        "gold_title_in_main_input",
        "gold_title_in_sub_input",
        "gold_docid_in_pretool_input",
        "evidence_label_in_prompt",
        "sub_saw_main_reports_field",
        "posthoc_query_rewrite",
    ]
    leaks = [k for k in leak_keys if checks.get(k)]
    protocol_fail = []
    if not checks.get("session_ids_isolated", True):
        protocol_fail.append("session_ids_isolated")
    if report_events and not checks.get("main_consumed_report", True):
        protocol_fail.append("main_consumed_report")
    if report_events and not checks.get("report_from_sub_session", True):
        protocol_fail.append("report_from_sub_session")

    return {
        "episode_id": events[0].get("episode_id") if events else None,
        "raw_path": str(raw_path),
        "checks": checks,
        "leaks": leaks,
        "protocol_failures": protocol_fail,
        "pass": (not leaks) and (not protocol_fail),
        "n_events": len(events),
        "n_main_sessions": len(main_sids),
        "n_sub_sessions": len(sub_sids),
    }


def audit_dir(traj_dir: str | Path) -> dict[str, Any]:
    traj_dir = Path(traj_dir)
    results = []
    for raw in sorted(traj_dir.glob("*.raw.jsonl")):
        results.append(audit_episode(raw))
    n = len(results)
    n_pass = sum(1 for r in results if r.get("pass"))
    return {
        "n_episodes": n,
        "n_pass": n_pass,
        "pass_rate": (n_pass / n) if n else 0.0,
        "results": results,
    }
