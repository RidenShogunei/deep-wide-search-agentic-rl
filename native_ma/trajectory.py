"""Raw trajectory event writer (append-only JSONL)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from native_ma import PROMPT_SCHEMA_VERSION, SCHEMA_VERSION


class RawTrajectoryWriter:
    def __init__(
        self,
        out_dir: str | Path,
        *,
        episode_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = episode_id or str(uuid.uuid4())
        self.path = self.out_dir / f"{self.episode_id}.raw.jsonl"
        self.labels_path = self.out_dir / f"{self.episode_id}.labels.json"
        self.event_idx = 0
        self.meta = {
            "episode_id": self.episode_id,
            "schema_version": SCHEMA_VERSION,
            "prompt_schema_version": PROMPT_SCHEMA_VERSION,
            "created_at": time.time(),
            **(meta or {}),
        }
        self.emit("episode_start", self.meta)

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        role: str | None = None,
        session_id: str | None = None,
    ) -> str:
        event_id = f"{self.episode_id}:{self.event_idx}"
        self.event_idx += 1
        row = {
            "event_id": event_id,
            "episode_id": self.episode_id,
            "ts": time.time(),
            "event_type": event_type,
            "role": role,
            "session_id": session_id,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return event_id

    def write_labels(self, labels: dict[str, Any]) -> Path:
        """Offline-only labels (answer/gold/evidence). Never merge into model prompts."""
        blob = {
            "episode_id": self.episode_id,
            "schema_version": SCHEMA_VERSION,
            **labels,
        }
        self.labels_path.write_text(
            json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.labels_path

    def load_events(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
