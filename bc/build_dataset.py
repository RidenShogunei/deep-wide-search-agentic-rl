#!/usr/bin/env python3
"""Build Main/Sub BC SFT jsonl from BrowseComp-Plus (train split only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.splits import load_or_create_split
from bc.teacher import generate_bc_datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument("--out-main", type=Path, default=ROOT / "data" / "bc" / "main_sft.jsonl")
    ap.add_argument("--out-sub", type=Path, default=ROOT / "data" / "bc" / "sub_sft_teacher.jsonl")
    ap.add_argument("--split", type=Path, default=ROOT / "data" / "bc" / "split_ids.json")
    ap.add_argument("--n", type=int, default=64, help="Max train queries")
    ap.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Dangerous: include holdout ids",
    )
    args = ap.parse_args()
    if not args.data.exists():
        raise SystemExit(f"Missing {args.data}")

    split = load_or_create_split(args.data, args.split)
    allowed = set(split["train_ids"])
    if args.allow_holdout:
        allowed |= set(split["holdout_ids"])

    info = generate_bc_datasets(
        args.data,
        args.out_main,
        args.out_sub,
        n=args.n,
        allowed_ids=allowed,
        drop_sub_answer_leak=True,
    )
    info["n_train_pool"] = split["n_train"]
    info["n_holdout_pool"] = split["n_holdout"]
    print(info)
    print("BC_DATA_OK")


if __name__ == "__main__":
    main()
