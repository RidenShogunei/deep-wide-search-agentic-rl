"""Multi-role trajectory logging for Main/Sub episodes."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class StepRecord:
    episode_id: str
    role: str
    agent_id: str
    round_id: int
    observation: dict[str, Any]
    action: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] | None = None
    reward: float | None = None
    policy_version: int | None = None
    advantages: list[float] | float | None = None
    prompt_ids: list[int] = field(default_factory=list)
    response_ids: list[int] = field(default_factory=list)
    response_mask: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiAgentTrajectoryLogger:
    def __init__(
        self,
        out_dir: str | Path,
        *,
        compact: bool = False,
        save_episodes: bool = True,
        append_jsonl: bool = True,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = str(uuid.uuid4())
        self.steps: list[StepRecord] = []
        self.jsonl_path = self.out_dir / "trajectories.jsonl"
        self.compact = bool(compact)
        self.save_episodes = bool(save_episodes)
        self.append_jsonl = bool(append_jsonl)

    def new_episode(self, episode_id: str | None = None) -> str:
        self.episode_id = episode_id or str(uuid.uuid4())
        self.steps = []
        return self.episode_id

    def log(
        self,
        *,
        role: str,
        agent_id: str,
        round_id: int,
        observation: dict[str, Any],
        action: dict[str, Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        report: dict[str, Any] | None = None,
        reward: float | None = None,
        policy_version: int | None = None,
        advantages: list[float] | float | None = None,
        prompt_ids: list[int] | None = None,
        response_ids: list[int] | None = None,
        response_mask: list[int] | None = None,
    ) -> StepRecord:
        rec = StepRecord(
            episode_id=self.episode_id,
            role=role,
            agent_id=agent_id,
            round_id=round_id,
            observation=observation if not self.compact else {
                "question": (observation or {}).get("question"),
                "goal": (observation or {}).get("goal"),
            },
            action=action,
            tool_calls=tool_calls or [] if not self.compact else [
                {
                    "name": tc.get("name"),
                    "args": tc.get("args"),
                    "result_summary": (tc.get("result_summary") or "")[:240],
                }
                for tc in (tool_calls or [])
            ],
            report=report,
            reward=reward,
            policy_version=policy_version,
            advantages=advantages,
            prompt_ids=[] if self.compact else (prompt_ids or []),
            response_ids=[] if self.compact else (response_ids or []),
            response_mask=[] if self.compact else (response_mask or []),
        )
        self.steps.append(rec)
        if self.append_jsonl and not self.compact:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        return rec

    def save_episode(self, meta: Optional[dict[str, Any]] = None) -> Path:
        path = self.out_dir / f"episode_{self.episode_id}.json"
        if not self.save_episodes:
            # Still return a path for API compatibility; write tiny stub.
            stub = {
                "episode_id": self.episode_id,
                "meta": meta or {},
                "n_steps": len(self.steps),
                "compact": True,
            }
            path.write_text(json.dumps(stub, ensure_ascii=False), encoding="utf-8")
            return path
        payload = {
            "episode_id": self.episode_id,
            "steps": [s.to_dict() for s in self.steps],
            "meta": meta or {},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
