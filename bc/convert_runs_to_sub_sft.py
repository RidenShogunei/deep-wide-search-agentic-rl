#!/usr/bin/env python3
"""Convert BrowseComp-Plus official run trajectories into Sub-agent SFT jsonl.

Official runs are single-agent (repeated ``search`` → final answer). We reshape
them into Main→Sub style demos:

  Main-like goal (from the search intent)
    → Sub search / get_document turns (real tool I/O from the run)
    → JSON report {claims, evidence, sources}

Example:
  python bc/convert_runs_to_sub_sft.py \\
    --runs data/decrypted_run_files/bm25/gpt5.jsonl \\
    --out data/bc/sub_sft.jsonl --n 64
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

from multi_agent.schemas import SUB_SYSTEM_PROMPT
from envs.browsecomp_plus.tools import truncate_snippet
from bc.snippet_clean import claim_from_snippet, evidence_from_snippet

# Align with BrowseComp-Plus official main-eval: search-only, 512-token snippets.
_SNIPPET_MAX_TOKENS = 512


def _snippet(text: str, n: int = 220) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:n]


def _snippet_tokens(text: str, max_tokens: int = _SNIPPET_MAX_TOKENS) -> str:
    return truncate_snippet(text or "", max_tokens)


def _clean_finding(text: str, n: int = 160) -> str:
    """Backward-compatible alias → short claim cleaner."""
    return claim_from_snippet(text, n)


def _parse_args_blob(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _parse_search_hits(output: Any) -> list[dict[str, Any]]:
    """Normalize tool output into a list of {docid, snippet, score}."""
    if output is None:
        return []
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
    for item in data[:5]:
        if not isinstance(item, dict):
            continue
        docid = str(item.get("docid") or item.get("id") or "")
        snippet = item.get("snippet") or item.get("text") or item.get("content") or ""
        if not docid and not snippet:
            continue
        hits.append(
            {
                "docid": docid or "unknown",
                # Keep official run snippets as-is (already ~512 tokens); do not char-clip.
                "snippet": str(snippet),
                "score": item.get("score"),
            }
        )
    return hits


def _goal_from_searches(queries: list[str], question: str) -> str:
    """Task-style goal from the QUESTION (not the search query).

    Official run queries stay as tool calls, so demos teach:
    Goal (task) → reformulate into keyword searches (from the run).
    """
    del queries  # kept in signature for call-site compatibility
    q = re.sub(r"\s+", " ", (question or "").strip())
    if len(q) > 160:
        q = q[:157].rstrip() + "..."
    if not q:
        q = "the assigned research question"
    return f"Gather evidence to help answer: {q}"


def _format_search_obs(hits: list[dict[str, Any]]) -> str:
    """Mirror serve-time search obs: top-k with ~512-token snippets, no extra char cap."""
    if not hits:
        return "[tool:search] No results."
    lines = ["[tool:search] Search results:"]
    for i, h in enumerate(hits[:5], 1):
        snip = _snippet_tokens(str(h.get("snippet") or ""))
        lines.append(f"{i}. docid={h['docid']} score={h.get('score')}\n{snip}")
    return "\n\n".join(lines)


def _format_doc_obs(docid: str, snippet: str) -> str:
    # Converter only has run snippets (not full corpus docs). Keep long; no 1200 char gate.
    body = _snippet_tokens(snippet, _SNIPPET_MAX_TOKENS)
    return f"[tool:get_document] Document {docid}:\n\n{body}"


def _build_report(hits: list[dict[str, Any]], question: str) -> dict[str, Any]:
    """Supervised report: short cleaned facts (never title/date chrome)."""
    del question
    claims, evidence, sources = [], [], []
    for h in hits:
        snip = str(h.get("snippet") or "")
        finding = claim_from_snippet(snip, 120)
        ev = evidence_from_snippet(snip, 200)
        if finding:
            claims.append(finding)
        if ev:
            evidence.append(ev)
        if h.get("docid") and h["docid"] != "unknown":
            sources.append(str(h["docid"]))

    def _dedupe(xs: list[str]) -> list[str]:
        out, seen = [], set()
        for x in xs:
            k = x.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(x)
        return out

    claims = _dedupe(claims)[:3]
    evidence = _dedupe(evidence)[:3]
    sources = list(dict.fromkeys(sources))[:6]
    if not claims:
        # Still avoid chrome; keep a neutral no-evidence claim.
        claims = ["No clear factual finding in the retrieved snippets yet."]
        evidence = claims[:]
    return {"claims": claims, "evidence": evidence, "sources": sources}


def segment_search_steps(
    result_steps: list[dict[str, Any]],
    chunk_size: int = 2,
) -> list[list[dict[str, Any]]]:
    """Group consecutive search tool_calls into Sub-sized chunks."""
    searches = [
        s
        for s in result_steps
        if s.get("type") == "tool_call" and (s.get("tool_name") or "") == "search"
    ]
    if not searches:
        return []
    chunks = []
    for i in range(0, len(searches), chunk_size):
        chunks.append(searches[i : i + chunk_size])
    return chunks


def chunk_to_sub_demo(
    *,
    query_id: str,
    question: str,
    chunk: list[dict[str, Any]],
    chunk_idx: int,
    add_get_document: bool = False,
    tool_budget: int = 3,
) -> dict[str, Any] | None:
    queries: list[str] = []
    all_hits: list[dict[str, Any]] = []
    turns: list[dict[str, str]] = []

    for step in chunk:
        args = _parse_args_blob(step.get("arguments"))
        q = str(args.get("query") or args.get("q") or "").strip()
        if not q:
            continue
        queries.append(q)
        hits = _parse_search_hits(step.get("output"))
        all_hits.extend(hits)

        turns.append(
            {
                "role": "assistant",
                "content": (
                    f'<tool_call>{{"name":"search","arguments":{{"query":{json.dumps(q, ensure_ascii=False)}}}}}</tool_call>'
                ),
            }
        )
        turns.append({"role": "user", "content": _format_search_obs(hits)})

        if add_get_document and hits:
            top = hits[0]
            docid = top["docid"]
            turns.append(
                {
                    "role": "assistant",
                    "content": (
                        f'<tool_call>{{"name":"get_document","arguments":{{"docid":{json.dumps(docid)}}}}}</tool_call>'
                    ),
                }
            )
            turns.append(
                {
                    "role": "user",
                    "content": _format_doc_obs(docid, top["snippet"]),
                }
            )

    if not queries:
        return None

    # Respect Sub tool budget: keep prefix that fits ~tool_budget calls
    # (search + optional get_document count as calls)
    if add_get_document:
        max_searches = max(1, tool_budget // 2)
    else:
        max_searches = tool_budget
    # Rebuild with truncated searches if needed
    if len(queries) > max_searches:
        # keep first max_searches searches worth of turns (2 or 4 msgs each)
        per = 4 if add_get_document else 2
        turns = turns[: max_searches * per]
        queries = queries[:max_searches]
        # recompute hits for report from truncated portion
        all_hits = []
        for step in chunk[:max_searches]:
            all_hits.extend(_parse_search_hits(step.get("output")))

    goal = _goal_from_searches(queries, question)
    report = _build_report(all_hits, question)
    messages = [
        {"role": "system", "content": SUB_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Goal: {goal}\n"
                f"Context: {json.dumps({'question': question, 'query_id': query_id}, ensure_ascii=False)}\n"
                f"You may use at most {tool_budget} tool calls. "
                "Rewrite the Goal into keyword search queries (do not paste the Goal as the query). "
                "Then output a JSON report with short factual claims (no title/date chrome)."
            ),
        },
        *turns,
        {
            "role": "user",
            "content": (
                "Budget exhausted. Output ONLY the JSON report now "
                "(no <tool_call>)."
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(report, ensure_ascii=False),
        },
    ]
    return {
        "query_id": query_id,
        "tag": f"run_sub_{chunk_idx}",
        "goal": goal,
        "source": "browsecomp_plus_runs",
        "messages": messages,
    }


def load_questions(decrypted_jsonl: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with decrypted_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row.get("query_id"))
            out[qid] = row
    return out


def convert_runs(
    runs_path: Path,
    questions: dict[str, dict[str, Any]],
    *,
    allowed_ids: set[str] | None = None,
    n: int | None = None,
    chunk_size: int = 2,
    max_chunks_per_query: int = 3,
    only_completed: bool = True,
    add_get_document: bool = False,
    tool_budget: int = 3,
    drop_answer_leak: bool = True,
) -> list[dict[str, Any]]:
    from bc.splits import message_blob_has_answer

    demos: list[dict[str, Any]] = []
    seen = 0
    n_dropped_leak = 0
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
                question = f"query_id={qid}"
            chunks = segment_search_steps(row.get("result") or [], chunk_size=chunk_size)
            if not chunks:
                continue
            seen += 1
            for ci, chunk in enumerate(chunks[:max_chunks_per_query]):
                demo = chunk_to_sub_demo(
                    query_id=qid,
                    question=question,
                    chunk=chunk,
                    chunk_idx=ci,
                    add_get_document=add_get_document,
                    tool_budget=tool_budget,
                )
                if not demo:
                    continue
                if drop_answer_leak and message_blob_has_answer(demo["messages"], answer):
                    n_dropped_leak += 1
                    continue
                demos.append(demo)
    # stash for caller stats
    convert_runs.last_drop_leak = n_dropped_leak  # type: ignore[attr-defined]
    return demos


def main():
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
        help="Decrypted queries for question text / ids",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "sub_sft.jsonl",
    )
    ap.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
        help="Train/holdout id file (created if missing)",
    )
    ap.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Dangerous: also use holdout ids (default: train only)",
    )
    ap.add_argument("--n", type=int, default=None, help="Max TRAIN queries to convert")
    ap.add_argument("--chunk-size", type=int, default=2, help="Searches per Sub demo")
    ap.add_argument("--max-chunks-per-query", type=int, default=3)
    ap.add_argument("--tool-budget", type=int, default=3)
    ap.add_argument(
        "--with-get-document",
        action="store_true",
        help="Synthesize get_document turns (off by default; matches official main-eval search-only)",
    )
    ap.add_argument(
        "--no-get-document",
        action="store_true",
        help=argparse.SUPPRESS,  # legacy alias; search-only is now default
    )
    ap.add_argument(
        "--keep-answer-leak",
        action="store_true",
        help="Do not drop demos whose text contains the gold answer",
    )
    args = ap.parse_args()

    if not args.runs.exists():
        raise SystemExit(f"Missing runs file: {args.runs}")
    if not args.data.exists():
        raise SystemExit(f"Missing decrypted queries: {args.data}")

    from bc.splits import load_or_create_split

    split = load_or_create_split(args.data, args.split)
    train_ids = set(split["train_ids"])
    holdout_ids = set(split["holdout_ids"])
    allowed = train_ids | holdout_ids if args.allow_holdout else train_ids

    questions = load_questions(args.data)
    demos = convert_runs(
        args.runs,
        questions,
        allowed_ids=allowed,
        n=args.n,
        chunk_size=args.chunk_size,
        max_chunks_per_query=args.max_chunks_per_query,
        add_get_document=bool(args.with_get_document),
        tool_budget=args.tool_budget,
        drop_answer_leak=not args.keep_answer_leak,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d in demos:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    used_qids = {str(d["query_id"]) for d in demos}
    n_search = n_get = 0
    for d in demos:
        for m in d["messages"]:
            if m["role"] != "assistant":
                continue
            if '"name":"search"' in m["content"] or '"name": "search"' in m["content"]:
                n_search += 1
            if "get_document" in m["content"]:
                n_get += 1
    print(
        {
            "out": str(args.out),
            "split": str(args.split),
            "n_train_pool": len(train_ids),
            "n_holdout_pool": len(holdout_ids),
            "n_demos": len(demos),
            "n_query_ids_used": len(used_qids),
            "overlap_holdout": len(used_qids & holdout_ids),
            "dropped_answer_leak": getattr(convert_runs, "last_drop_leak", 0),
            "assistant_search_turns": n_search,
            "assistant_get_document_turns": n_get,
        }
    )
    if used_qids & holdout_ids and not args.allow_holdout:
        raise SystemExit("BUG: holdout ids leaked into Sub SFT")
    print("SUB_SFT_FROM_RUNS_OK")


if __name__ == "__main__":
    main()
