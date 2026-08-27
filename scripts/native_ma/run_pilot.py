#!/usr/bin/env python3
"""Stage B/C: run native Main–Sub episodes (smoke or pilot)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.audit_leakage import audit_episode
from native_ma.convert_sft import convert_dir
from native_ma.metrics import write_report
from native_ma.runner import NativeMARunner, _load_task_by_id


def _pick_ids(split_path: Path, n: int, seed: int) -> list[str]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = list(split["train_ids"])
    rng = random.Random(seed)
    rng.shuffle(train_ids)
    return train_ids[:n]


def _existing_query_ids(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for p in out_dir.glob("*.summary.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        qid = s.get("query_id")
        if qid is not None:
            done.add(str(qid))
    return done


def _load_all_summaries(out_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(out_dir.glob("*.summary.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ids", nargs="*", default=None, help="Explicit query_ids")
    ap.add_argument("--split", default=str(ROOT / "data/bc/split_ids.json"))
    ap.add_argument(
        "--decrypted", default=str(ROOT / "data/browsecomp_plus_decrypted.jsonl")
    )
    ap.add_argument("--index", default=str(ROOT / "indexes/bm25"))
    ap.add_argument("--out", default=str(ROOT / "trajectories/native_ma"))
    ap.add_argument(
        "--no-harness",
        action="store_true",
        help="(Debug only) Force MiniMax-direct sessions instead of Harness",
    )
    ap.add_argument(
        "--allow-direct-fallback",
        action="store_true",
        help="If Harness errors/empty, fall back to MiniMax-direct (default: off)",
    )
    ap.add_argument("--max-main-rounds", type=int, default=3)
    ap.add_argument("--sub-max-searches", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Disable step-by-step console progress (default: verbose)",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip query_ids that already have *.summary.json under --out (resume)",
    )
    args = ap.parse_args()

    prefer_harness = not bool(args.no_harness)
    allow_direct_fallback = bool(args.allow_direct_fallback)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(args.ids) if args.ids else _pick_ids(Path(args.split), args.n, args.seed)
    skipped = 0
    if args.skip_existing:
        done = _existing_query_ids(out_dir)
        before = len(ids)
        ids = [q for q in ids if str(q) not in done]
        skipped = before - len(ids)
    print("RUN_IDS", ids, flush=True)
    print(
        "HARNESS",
        {
            "prefer_harness": prefer_harness,
            "allow_direct_fallback": allow_direct_fallback,
            "harness_mode": "spawn_b" if prefer_harness else "direct",
            "verbose": not bool(args.quiet),
            "skip_existing": bool(args.skip_existing),
            "n_skipped": skipped,
            "n_todo": len(ids),
            "out": str(out_dir),
        },
        flush=True,
    )
    if not ids:
        print("NOTHING_TO_RUN (all ids already have summaries)", flush=True)
        convert_stats = convert_dir(out_dir, out_dir / "derived_sft.jsonl")
        convert_em = convert_dir(
            out_dir,
            out_dir / "derived_sft_em.jsonl",
            require_em=True,
            require_submit_report=True,
        )
        all_summ = _load_all_summaries(out_dir)
        report = write_report(
            out_dir,
            ROOT / "outputs/native_ma/pilot_report.json",
            audit={"n": 0, "n_pass": 0, "results": []},
        )
        print("CONVERT", json.dumps(convert_stats, ensure_ascii=False))
        print("CONVERT_EM", json.dumps(convert_em, ensure_ascii=False))
        print("REPORT", json.dumps(report, ensure_ascii=False)[:2000])
        print("NATIVE_MA_RUN_OK", "n=", len(all_summ), "(resume empty)")
        return 0

    runner = NativeMARunner(
        index_path=args.index,
        trajectory_dir=args.out,
        session_root=str(Path(args.out) / "sessions"),
        max_main_rounds=args.max_main_rounds,
        sub_max_searches=args.sub_max_searches,
        prefer_harness=prefer_harness,
        allow_direct_fallback=allow_direct_fallback,
        model=args.model,
        verbose=not bool(args.quiet),
    )

    summaries = []
    audits = []
    for qid in ids:
        task = _load_task_by_id(args.decrypted, qid)
        print("EPISODE_START", qid, flush=True)
        summary = runner.run_task(task, split="train")
        aud = audit_episode(summary["raw_path"], summary["labels_path"])
        summaries.append(summary)
        audits.append(aud)
        print(
            "EPISODE_DONE",
            json.dumps(
                {
                    "query_id": qid,
                    "episode_id": summary["episode_id"],
                    "em": summary["metrics"].get("final_em"),
                    "n_search": summary["metrics"].get("n_search"),
                    "final_answer": summary["metrics"].get("final_answer"),
                    "audit_pass": aud.get("pass"),
                    "leaks": aud.get("leaks"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    convert_stats = convert_dir(out_dir, out_dir / "derived_sft.jsonl")
    convert_em = convert_dir(
        out_dir,
        out_dir / "derived_sft_em.jsonl",
        require_em=True,
        require_submit_report=True,
    )
    report = write_report(
        out_dir,
        ROOT / "outputs/native_ma/pilot_report.json",
        audit={
            "n": len(audits),
            "n_pass": sum(1 for a in audits if a.get("pass")),
            "results": audits,
        },
    )
    print("CONVERT", json.dumps(convert_stats, ensure_ascii=False))
    print("CONVERT_EM", json.dumps(convert_em, ensure_ascii=False))
    print("REPORT", json.dumps(report, ensure_ascii=False)[:2000])
    print("NATIVE_MA_RUN_OK", "n=", len(summaries), "skipped=", skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
