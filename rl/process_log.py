"""Compact RL process logger (metrics only — avoids huge trajectory dumps)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class ProcessLogger:
    """Append-only JSONL of per-rollout / per-epoch process metrics."""

    def __init__(self, out_dir: str | Path, name: str = "process"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rollout_path = self.out_dir / f"{name}_rollouts.jsonl"
        self.epoch_path = self.out_dir / f"{name}_epochs.jsonl"

    def log_rollout(self, record: dict[str, Any]) -> None:
        row = {"ts": time.time(), **record}
        with self.rollout_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def log_epoch(self, record: dict[str, Any]) -> None:
        row = {"ts": time.time(), **record}
        with self.epoch_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        # also keep a small rolling summary for quick inspection
        summary = self.out_dir / "process_latest_epoch.json"
        summary.write_text(json.dumps(row, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
