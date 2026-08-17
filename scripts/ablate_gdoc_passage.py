#!/usr/bin/env python3
"""Ablate gdoc=1 & answer_in_snippets=0: full doc vs expanded passage.

Distinguishes Sub query/doc selection vs retrieval interface truncation.

Reads outputs/diag_oracle_subgoal.jsonl and re-scores retrieved gold docs:
  - answer_in_full_doc (task gold/evidence text or BM25 get_document)
  - answer_in_snippet_512 / 1024 / 2048 (truncate full text)

No LLM required for the offline path.

Example:
  python scripts/ablate_gdoc_passage.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.tools import BrowseCompPlusTools, truncate_snippet
from rl.reward import gold_in_retrieval_text


def _doc_map(task: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in ("gold_docs", "evidence_docs"):
        for d in task.get(key) or []:
            if isinstance(d, dict) and d.get("docid") is not None:
                out[str(d["docid"])] = str(d.get("text") or "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--diag",
        type=Path,
        default=ROOT / "outputs" / "diag_oracle_subgoal.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "ablate_gdoc_passage.jsonl",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs" / "ablate_gdoc_passage_summary.json",
    )
    ap.add_argument(
        "--decrypted",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument("--path", choices=["oracle_path", "live_path", "both"], default="both")
    ap.add_argument(
        "--fetch-missing",
        action="store_true",
        help="If doc text missing in task, fetch via BM25 get_document",
    )
    ap.add_argument("--snippet-sizes", type=str, default="512,1024,2048")
    args = ap.parse_args()

    tasks = {str(t.get("query_id")): t for t in load_decrypted_jsonl(args.decrypted)}
    sizes = [int(x) for x in args.snippet_sizes.split(",") if x.strip()]
    paths = ["oracle_path", "live_path"] if args.path == "both" else [args.path]

    tools = None
    if args.fetch_missing:
        tools = BrowseCompPlusTools.from_bm25(
            index_path=ROOT / "indexes" / "bm25",
            browsecomp_plus_root=ROOT / "third_party" / "BrowseComp-Plus",
            k=5,
            snippet_max_tokens=512,
            include_get_document=True,
        )

    rows_out: list[dict[str, Any]] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.diag.open() as f, args.out.open("w", encoding="utf-8") as fout:
        for line in f:
            rec = json.loads(line)
            qid = str(rec.get("query_id"))
            task = tasks.get(qid)
            if not task:
                continue
            gold = str(task.get("answer") or rec.get("gold_answer") or "")
            dmap = _doc_map(task)

            for pkey in paths:
                m = rec.get(pkey) or {}
                if not m:
                    continue
                if float(m.get("gold_doc_hit") or 0) < 0.5:
                    continue
                if m.get("answer_in_snippets"):
                    continue
                docids = list(m.get("retrieved_gold_docids") or [])
                full_texts: list[str] = []
                fetched = []
                for did in docids:
                    text = dmap.get(str(did), "")
                    src = "task"
                    if not text and tools is not None:
                        tr = tools.get_document(str(did))
                        text = tr.content or ""
                        src = "bm25_get_document"
                    if text:
                        full_texts.append(text)
                        fetched.append({"docid": did, "source": src, "chars": len(text)})

                ans_full = gold_in_retrieval_text(gold, full_texts) if full_texts else False
                snip_hits = {}
                for ntok in sizes:
                    expanded = [truncate_snippet(t, ntok) for t in full_texts]
                    snip_hits[f"answer_in_snippet_{ntok}"] = gold_in_retrieval_text(
                        gold, expanded
                    )

                row = {
                    "query_id": qid,
                    "path": pkey,
                    "gold_answer": gold,
                    "gold_doc_hit": m.get("gold_doc_hit"),
                    "answer_in_snippets_orig": False,
                    "answer_in_report_orig": m.get("answer_in_report"),
                    "retrieved_gold_docids": docids,
                    "docs_fetched": fetched,
                    "answer_in_full_doc": bool(ans_full),
                    **snip_hits,
                    "first_loss_stage_orig": m.get("first_loss_stage"),
                    "interpretation": (
                        "interface_truncation"
                        if ans_full
                        else "answer_absent_or_mismatch_in_retrieved_gold_doc"
                    ),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_out.append(row)

    by_path: dict[str, list] = {"oracle_path": [], "live_path": []}
    for r in rows_out:
        by_path.setdefault(r["path"], []).append(r)

    def summarize(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs) or 1
        interp = Counter(r["interpretation"] for r in rs)
        out = {
            "n": len(rs),
            "frac_answer_in_full_doc": sum(1 for r in rs if r["answer_in_full_doc"]) / n,
            "interpretation": dict(interp),
        }
        for ntok in sizes:
            key = f"answer_in_snippet_{ntok}"
            out[f"frac_{key}"] = sum(1 for r in rs if r.get(key)) / n
        return out

    summary = {
        "diag": str(args.diag),
        "out": str(args.out),
        "n_rows": len(rows_out),
        "oracle_path": summarize(by_path.get("oracle_path") or []),
        "live_path": summarize(by_path.get("live_path") or []),
        "recommendation": {
            "if_frac_full_doc_high": "enable get_document or raise snippet_max_tokens (interface limit)",
            "if_frac_full_doc_low": "Sub retrieved wrong gold-adjacent docs / answer string mismatch — train retrieval queries",
        },
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("ABLATE_GDOC_PASSAGE_OK")


if __name__ == "__main__":
    main()
