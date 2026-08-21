#!/usr/bin/env python3
"""Aggregate pilot metrics + leakage audit for trajectories/native_ma."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.audit_leakage import audit_dir
from native_ma.convert_sft import convert_dir
from native_ma.metrics import write_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default=str(ROOT / "trajectories/native_ma"))
    ap.add_argument("--out", default=str(ROOT / "outputs/native_ma/pilot_report.json"))
    args = ap.parse_args()
    audit = audit_dir(args.traj)
    convert_stats = convert_dir(args.traj, Path(args.traj) / "derived_sft.jsonl")
    report = write_report(args.traj, args.out, audit=audit)
    report["convert"] = convert_stats
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
