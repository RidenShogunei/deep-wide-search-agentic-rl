#!/usr/bin/env python3
"""Reclassify existing native_ma summary JSON files in-place (no API calls)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.metrics import reclassify_summary, write_report
from native_ma.audit_leakage import audit_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--report-out", default="")
    args = ap.parse_args()
    traj = Path(args.traj)
    n = 0
    for p in sorted(traj.glob("*.summary.json")):
        summary = json.loads(p.read_text(encoding="utf-8"))
        updated = reclassify_summary(summary)
        p.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        n += 1
    print("RECLASSIFIED", n)
    if args.report_out:
        audit = audit_dir(traj)
        report = write_report(traj, args.report_out, audit=audit)
        print(json.dumps({k: report.get(k) for k in (
            "n", "means", "failure_counts", "quality_flag_counts",
            "process_clean_rate", "success_rate_em",
        )}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
