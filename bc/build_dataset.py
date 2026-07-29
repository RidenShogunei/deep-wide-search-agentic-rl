#!/usr/bin/env python3
"""Build Main/Sub BC SFT jsonl from BrowseComp-Plus decrypted data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.teacher import generate_bc_datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "browsecomp_plus_decrypted.jsonl",
    )
    ap.add_argument("--out-main", type=Path, default=ROOT / "data" / "bc" / "main_sft.jsonl")
    ap.add_argument("--out-sub", type=Path, default=ROOT / "data" / "bc" / "sub_sft.jsonl")
    ap.add_argument("--n", type=int, default=32)
    args = ap.parse_args()
    if not args.data.exists():
        raise SystemExit(f"Missing {args.data}")
    info = generate_bc_datasets(args.data, args.out_main, args.out_sub, n=args.n)
    print(info)
    print("BC_DATA_OK")


if __name__ == "__main__":
    main()
