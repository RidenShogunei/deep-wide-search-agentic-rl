#!/usr/bin/env python3
"""Build fixed, evidence-sufficient Sub reports for Main-only GRPO.

Reports are constructed from gold/evidence docs (BC teacher style), preferring
snippets that contain the gold answer so EM is recoverable from the prompt.

Output JSONL: {query_id, reports, n_docs, answer_in_evidence, source}.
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


def _snippet(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:n]


def _title_from_doc(doc: dict[str, Any]) -> str:
    text = doc.get("text") or ""
    m = re.search(r"title:\s*(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()[:120]
    return _snippet(text, 80) or str(doc.get("docid"))


def _window_around_answer(text: str, answer: str, n: int) -> str | None:
    if not text or not answer:
        return None
    low = text.lower()
    key = answer.lower().strip()
    if not key:
        return None
    idx = low.find(key)
    if idx < 0:
        return None
    half = max(40, (n - len(answer)) // 2)
    start = max(0, idx - half)
    end = min(len(text), idx + len(answer) + half)
    return re.sub(r"\s+", " ", text[start:end]).strip()[:n]


def report_from_gold_docs(
    row: dict[str, Any],
    *,
    max_docs: int = 3,
    claim_len: int = 400,
    evidence_len: int = 800,
) -> tuple[list[dict[str, Any]], bool]:
    """Return (reports, answer_in_evidence)."""
    question = row.get("query") or row.get("question") or ""
    answer = str(row.get("answer") or row.get("gold_answer") or "")
    evidence = row.get("evidence_docs") or row.get("gold_docs") or []
    docs = list(evidence)[:max_docs]
    if not docs:
        return [], False

    reports: list[dict[str, Any]] = []
    answer_hit = False
    for i, doc in enumerate(docs):
        text = str(doc.get("text") or "")
        title = _title_from_doc(doc)
        goal = f"Find evidence about: {title} (related to the question)."
        ans_win = _window_around_answer(text, answer, evidence_len)
        if ans_win:
            answer_hit = True
            claim = _window_around_answer(text, answer, claim_len) or _snippet(ans_win, claim_len)
            evid = ans_win
        else:
            claim = _snippet(text, claim_len)
            evid = _snippet(text, evidence_len)
        reports.append(
            {
                "agent_id": f"sub_{i}",
                "goal": goal,
                "report": {
                    "claims": [claim] if claim else [f"Related to: {question[:120]}"],
                    "evidence": [evid] if evid else [claim],
                    "sources": [str(doc.get("docid"))],
                },
            }
        )
    return reports, answer_hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--decrypted",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument(
        "--split-ids",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "fixed_main_reports.jsonl",
    )
    ap.add_argument("--max-docs", type=int, default=3)
    ap.add_argument("--claim-len", type=int, default=400)
    ap.add_argument("--evidence-len", type=int, default=800)
    ap.add_argument(
        "--require-answer-in-evidence",
        action="store_true",
        help="Keep only rows where gold answer appears in at least one doc snippet",
    )
    ap.add_argument(
        "--splits",
        default="train,holdout",
        help="Comma-separated: train,holdout,all",
    )
    args = ap.parse_args()

    from bc.splits import load_or_create_split
    from envs.browsecomp_plus.dataset import load_decrypted_jsonl

    tasks = load_decrypted_jsonl(args.decrypted)
    split = load_or_create_split(args.decrypted, args.split_ids)
    train_ids = set(split["train_ids"])
    holdout_ids = set(split["holdout_ids"])
    want = {s.strip().lower() for s in args.splits.split(",") if s.strip()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_write = 0
    n_ans = 0
    n_skip_docs = 0
    n_skip_ans = 0
    with args.out.open("w", encoding="utf-8") as f:
        for row in tasks:
            qid = str(row.get("query_id") or "")
            if "all" not in want:
                in_train = qid in train_ids
                in_hold = qid in holdout_ids
                if "train" in want and in_train:
                    pass
                elif "holdout" in want and in_hold:
                    pass
                else:
                    continue
            reports, ans_hit = report_from_gold_docs(
                row,
                max_docs=args.max_docs,
                claim_len=args.claim_len,
                evidence_len=args.evidence_len,
            )
            if not reports:
                n_skip_docs += 1
                continue
            if args.require_answer_in_evidence and not ans_hit:
                n_skip_ans += 1
                continue
            if ans_hit:
                n_ans += 1
            rec = {
                "query_id": qid,
                "reports": reports,
                "n_docs": len(reports),
                "answer_in_evidence": bool(ans_hit),
                "source": "gold_docs",
                "split": "holdout" if qid in holdout_ids else "train",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_write += 1

    print(
        f"[fixed_reports] wrote {n_write} → {args.out} "
        f"(answer_in_evidence={n_ans} skip_no_docs={n_skip_docs} "
        f"skip_no_ans={n_skip_ans})"
    )


if __name__ == "__main__":
    main()
