"""Offline teacher: BrowseComp-Plus gold evidence → Main/Sub BC demos."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable


def _snippet(text: str, n: int = 240) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:n]


def _title_from_doc(doc: dict[str, Any]) -> str:
    text = doc.get("text") or ""
    m = re.search(r"title:\s*(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()[:120]
    return _snippet(text, 80) or str(doc.get("docid"))


def build_main_demos(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Two supervised turns: SPAWN then ANSWER given synthetic reports."""
    question = row["query"]
    answer = row["answer"]
    evidence = row.get("evidence_docs") or row.get("gold_docs") or []
    docs = evidence[:2] if evidence else []
    if not docs:
        docs = [{"docid": "unknown", "text": question, "url": ""}]

    jobs = []
    reports = []
    for i, doc in enumerate(docs):
        goal = f"Find evidence about: {_title_from_doc(doc)} (related to the question)."
        jobs.append({"goal": goal, "budget": "3"})
        reports.append(
            {
                "agent_id": f"sub_{i}",
                "goal": goal,
                "report": {
                    "claims": [_snippet(doc.get("text") or "", 180)],
                    "evidence": [_snippet(doc.get("text") or "", 320)],
                    "sources": [str(doc.get("docid"))],
                },
            }
        )

    spawn_obs = {
        "question": question,
        "state": {"phase": "init", "spawned": 0},
        "reports": [],
        "budget": 6,
    }
    spawn_action = {"action": "SPAWN", "jobs": jobs}

    answer_obs = {
        "question": question,
        "state": {"phase": "after_spawn", "spawned": len(jobs)},
        "reports": reports,
        "budget": 2,
    }
    answer_action = {"action": "ANSWER", "answer": answer}

    demos = []
    for obs, act, tag in [
        (spawn_obs, spawn_action, "spawn"),
        (answer_obs, answer_action, "answer"),
    ]:
        user = (
            "Current planner observation (JSON):\n"
            + json.dumps(obs, ensure_ascii=False, indent=2)
            + "\n\nDecide SPAWN or ANSWER. Output one JSON object only."
        )
        demos.append(
            {
                "query_id": row.get("query_id"),
                "tag": tag,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are the Main Planner for a deep-search system. "
                            "Reply with one JSON object only: "
                            '{"action":"SPAWN","jobs":[{"goal":"...","budget":"3"}]} '
                            'or {"action":"ANSWER","answer":"..."}.'
                        ),
                    },
                    {"role": "user", "content": user},
                    {
                        "role": "assistant",
                        "content": json.dumps(act, ensure_ascii=False),
                    },
                ],
            }
        )
    return demos


def build_sub_demos(row: dict[str, Any]) -> list[dict[str, Any]]:
    """For each evidence doc: search → get_document → report."""
    question = row["query"]
    evidence = row.get("evidence_docs") or row.get("gold_docs") or []
    demos = []
    for i, doc in enumerate(evidence[:2]):
        docid = str(doc.get("docid"))
        title = _title_from_doc(doc)
        goal = f"Find evidence about: {title} (related to the question)."
        query = title[:120] or question[:120]
        text = doc.get("text") or ""
        report = {
            "claims": [_snippet(text, 180)],
            "evidence": [_snippet(text, 320)],
            "sources": [docid],
        }
        # Represent tool use as chat supervision (tool results as user messages)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a Sub Executor. Use search/get_document tool calls, "
                    "then output JSON report "
                    '{"claims":[],"evidence":[],"sources":[]}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\nContext: {json.dumps({'question': question})}\n"
                    "You may use at most 3 tool calls."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f'<tool_call>{{"name":"search","arguments":{{"query":{json.dumps(query)}}}}}</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[tool:search] Search results include docid={docid} "
                    f"snippet={_snippet(text, 200)}"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f'<tool_call>{{"name":"get_document","arguments":{{"docid":{json.dumps(docid)}}}}}</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": f"[tool:get_document] Document {docid}: {_snippet(text, 500)}",
            },
            {
                "role": "assistant",
                "content": json.dumps(report, ensure_ascii=False),
            },
        ]
        demos.append(
            {
                "query_id": row.get("query_id"),
                "tag": f"sub_{i}",
                "messages": messages,
            }
        )
    return demos


def generate_bc_datasets(
    decrypted_jsonl: str | Path,
    out_main: str | Path,
    out_sub: str | Path,
    n: int = 64,
    allowed_ids: set[str] | None = None,
    drop_sub_answer_leak: bool = True,
) -> dict[str, int]:
    from bc.splits import message_blob_has_answer

    decrypted_jsonl = Path(decrypted_jsonl)
    out_main = Path(out_main)
    out_sub = Path(out_sub)
    out_main.parent.mkdir(parents=True, exist_ok=True)
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    main_n = sub_n = 0
    n_tasks = 0
    n_sub_drop = 0
    with decrypted_jsonl.open("r", encoding="utf-8") as fin, out_main.open(
        "w", encoding="utf-8"
    ) as fmain, out_sub.open("w", encoding="utf-8") as fsub:
        for line in fin:
            if n_tasks >= n:
                break
            row = json.loads(line)
            qid = str(row.get("query_id"))
            if allowed_ids is not None and qid not in allowed_ids:
                continue
            n_tasks += 1
            answer = str(row.get("answer") or "")
            for d in build_main_demos(row):
                fmain.write(json.dumps(d, ensure_ascii=False) + "\n")
                main_n += 1
            for d in build_sub_demos(row):
                if drop_sub_answer_leak and message_blob_has_answer(
                    d["messages"], answer
                ):
                    n_sub_drop += 1
                    continue
                fsub.write(json.dumps(d, ensure_ascii=False) + "\n")
                sub_n += 1
    return {
        "n_tasks": n_tasks,
        "n_main": main_n,
        "n_sub": sub_n,
        "n_sub_dropped_answer_leak": n_sub_drop,
    }
