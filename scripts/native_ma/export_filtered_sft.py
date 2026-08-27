#!/usr/bin/env python3
"""Export quality-filtered DSH-native SFT JSONL from native_ma trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.convert_sft import convert_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--traj-dir",
        default=str(ROOT / "trajectories/native_ma/train_full_v14_dsh"),
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Defaults to <traj-dir>/filtered_sft",
    )
    args = ap.parse_args()

    traj_dir = Path(args.traj_dir)
    out_dir = Path(args.out_dir) if args.out_dir else traj_dir / "filtered_sft"
    out_dir.mkdir(parents=True, exist_ok=True)

    common = {
        "min_n_search": 1,
        "dsh_only": True,
        "require_submit_report": True,
    }

    exports = {
        "derived_sft_all.jsonl": {},
        "derived_sft_em.jsonl": {"require_em": True},
        "derived_sft_sub.jsonl": {"kinds": {"sub_dsh_sft"}},
        "derived_sft_main.jsonl": {"kinds": {"main_dsh_sft"}},
        "derived_sft_em_sub.jsonl": {
            "require_em": True,
            "kinds": {"sub_dsh_sft"},
        },
        "derived_sft_em_main.jsonl": {
            "require_em": True,
            "kinds": {"main_dsh_sft"},
        },
    }

    manifest: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "traj_dir": str(traj_dir),
        "out_dir": str(out_dir),
        "filters": {
            "min_n_search": 1,
            "dsh_only": True,
            "require_submit_report": True,
            "excludes": [
                "n_search=0 (MiniMax 429 / harness error)",
                "legacy path samples (non-dsh_session)",
            ],
        },
        "exports": {},
    }

    for name, extra in exports.items():
        stats = convert_dir(traj_dir, out_dir / name, **common, **extra)
        manifest["exports"][name] = stats
        print(name, json.dumps(stats, ensure_ascii=False))

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("MANIFEST", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
