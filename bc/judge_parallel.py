#!/usr/bin/env python3
"""LLM-judge whether BrowseComp-Plus run searches are parallelizable.

Uses MiniMax OpenAI-compatible Chat Completions.
Credentials from env / .env (never commit):

  MINIMAX_API_KEY
  MINIMAX_BASE_URL   (default https://api.minimax.io/v1)
  MINIMAX_MODEL      (default MiniMax-M2.5)

Example:
  python bc/judge_parallel.py --n 20 --out data/bc/parallel_judgments.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

JUDGE_SYSTEM = """You analyze deep-research search trajectories.
Decide which searches are independent (can run in parallel as separate Sub-agent jobs)
vs dependent (later search needs earlier results).

Return ONE JSON object only, no markdown:
{
  "subgoals": [{"id":"g1","description":"...","search_indices":[0,1]}],
  "edges": [{"from":"g1","to":"g2","reason":"..."}],
  "parallel_groups": [["g1","g3"],["g2"]],
  "parallelizable": true,
  "max_parallel_width": 2,
  "confidence": 0.0,
  "rationale": "one short sentence"
}

Rules:
- parallel_groups: each inner list can be SPAWNed together; lists are sequential stages.
- If almost everything depends on prior hits, set parallelizable=false and width=1.
- confidence in [0,1].
- search_indices refer to the numbered searches in the user message (0-based).
"""


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def extract_searches(row: dict[str, Any]) -> list[str]:
    out = []
    for step in row.get("result") or []:
        if step.get("type") != "tool_call" or step.get("tool_name") != "search":
            continue
        args = step.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        q = (args or {}).get("query") or ""
        if q:
            out.append(q)
    return out


def load_questions(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[str(r["query_id"])] = r
    return out


def parse_json_obj(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    # MiniMax thinking models may wrap with <think>...</think>
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"<thinking>[\s\S]*?</thinking>", "", text, flags=re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            raise ValueError(f"no json in model output: {text[:200]!r}")
        return json.loads(m.group(0))


def build_user_prompt(question: str, searches: list[str], max_searches: int = 24) -> str:
    shown = searches[:max_searches]
    lines = [f"[{i}] {q}" for i, q in enumerate(shown)]
    extra = ""
    if len(searches) > max_searches:
        extra = f"\n(... {len(searches) - max_searches} more searches omitted ...)"
    return (
        f"Question:\n{question}\n\n"
        f"Serial search queries actually issued ({len(searches)} total):\n"
        + "\n".join(lines)
        + extra
        + "\n\nJudge dependency / parallelizability."
    )


def judge_one(client, model: str, question: str, searches: list[str]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": build_user_prompt(question, searches)},
    ]
    last_err: Exception | None = None
    attempts = (
        {},
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "adaptive"}},
        {"thinking": {"type": "disabled"}},
        {},
    )
    for attempt, extra in enumerate(attempts):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2 if attempt < 3 else 0.0,
                max_tokens=8192,
                timeout=180,
                extra_body=extra or None,
            )
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            if not content:
                content = (getattr(msg, "reasoning_content", None) or "").strip()
            if not content:
                raise ValueError(f"empty model content (attempt {attempt})")
            return parse_json_obj(content)
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
            continue
    assert last_err is not None
    raise last_err


def _rewrite_keep_successes(path: Path) -> set[str]:
    """Keep only rows with a judgment; return their query_ids. Drops hard failures."""
    done: set[str] = set()
    if not path.exists():
        return done
    kept: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if "judgment" not in row:
                continue
            qid = row.get("query_id")
            if qid is None:
                continue
            done.add(str(qid))
            kept.append(json.dumps(row, ensure_ascii=False))
    with path.open("w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
    return done


def _load_done_ids(path: Path) -> set[str]:
    """Only successful judgments count as done (failed rows can be retried)."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if "judgment" not in row:
                continue
            qid = row.get("query_id")
            if qid is not None:
                done.add(str(qid))
    return done


def main():
    load_dotenv(ROOT / ".env")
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
        "--split",
        type=Path,
        default=ROOT / "data" / "bc" / "split_ids.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "bc" / "parallel_judgments.jsonl",
    )
    ap.add_argument(
        "--n",
        type=int,
        default=20,
        help="Max new trajectories to judge (0 = all eligible)",
    )
    ap.add_argument("--min-searches", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent Minimax requests (raise carefully for rate limits)",
    )
    ap.add_argument(
        "--train-only",
        action="store_true",
        help="Only judge custom train-split query ids",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Append and skip query_ids already present in --out",
    )
    args = ap.parse_args()

    api_key = os.environ.get("MINIMAX_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set MINIMAX_API_KEY (e.g. in .env)")
    base_url = os.environ.get("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    model = args.model or os.environ.get("MINIMAX_MODEL", "MiniMax-M2.5")

    try:
        from openai import OpenAI
    except ImportError as e:
        raise SystemExit("pip install openai") from e

    allowed: set[str] | None = None
    if args.train_only:
        from bc.splits import load_or_create_split

        split = load_or_create_split(args.data, args.split)
        allowed = set(split["train_ids"])
        print(f"[judge] train-only: {len(allowed)} ids")

    questions = load_questions(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        done = _rewrite_keep_successes(args.out)
        print(f"[judge] resume: keep {len(done)} successful; retry failures")
    else:
        done = set()

    # Collect eligible work items first
    jobs: list[tuple[str, str, list[str]]] = []
    with args.runs.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            if row.get("status") not in {None, "completed"}:
                continue
            qid = str(row.get("query_id"))
            if allowed is not None and qid not in allowed:
                continue
            if qid in done:
                continue
            searches = extract_searches(row)
            if len(searches) < args.min_searches:
                continue
            qrow = questions.get(qid) or {}
            question = qrow.get("query") or ""
            jobs.append((qid, question, searches))
            if args.n > 0 and len(jobs) >= args.n:
                break

    print(f"[judge] pending={len(jobs)} workers={args.workers}")

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    write_lock = threading.Lock()
    n_ok = n_fail = n_par = 0
    n_skip = len(done)

    def _client():
        return OpenAI(api_key=api_key, base_url=base_url)

    def _work(item: tuple[str, str, list[str]]):
        qid, question, searches = item
        client = _client()
        judgment = judge_one(client, model, question, searches)
        return qid, searches, judgment

    mode = "a" if args.resume else "w"
    with args.out.open(mode, encoding="utf-8") as fout:
        workers = max(1, int(args.workers))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_work, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                qid = futs[fut]
                try:
                    qid, searches, judgment = fut.result()
                    rec = {
                        "query_id": qid,
                        "n_search": len(searches),
                        "searches": searches,
                        "judgment": judgment,
                        "model": model,
                    }
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        n_ok += 1
                        if judgment.get("parallelizable"):
                            n_par += 1
                        cur = n_ok
                    print(
                        f"[{cur}] qid={qid} parallel={judgment.get('parallelizable')} "
                        f"width={judgment.get('max_parallel_width')} "
                        f"conf={judgment.get('confidence')}"
                    )
                except Exception as e:
                    with write_lock:
                        n_fail += 1
                    print(f"[fail] qid={qid} {e}")
                if args.sleep > 0:
                    time.sleep(args.sleep / max(1, workers))

    print(
        {
            "out": str(args.out),
            "ok": n_ok,
            "fail": n_fail,
            "skipped_resume": n_skip,
            "parallelizable_true": n_par,
            "model": model,
            "base_url": base_url,
            "train_only": args.train_only,
            "workers": args.workers,
        }
    )
    print("PARALLEL_JUDGE_OK" if n_ok else "PARALLEL_JUDGE_EMPTY")


if __name__ == "__main__":
    main()
