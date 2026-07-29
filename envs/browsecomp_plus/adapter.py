"""Unified BrowseComp-Plus Environment Adapter for veRL agent rollout."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .dataset import format_prompt
from .evaluator import BrowseCompPlusEvaluator, EvalResult
from .tools import BrowseCompPlusTools, ToolResult


@dataclass
class EpisodeCost:
    n_search: int = 0
    n_get_document: int = 0
    n_turns: int = 0
    n_tokens: int = 0
    wall_time_s: float = 0.0


@dataclass
class Trajectory:
    episode_id: str
    question: str
    actions: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    response: str
    reward: float
    cost: dict[str, Any]
    query_id: Optional[str] = None
    gold_answer: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BrowseCompPlusEnvAdapter:
    """
    Adapter that preserves BrowseComp-Plus capabilities:
    question / retrieval (search) / browsing (get_document) / evaluator.
    """

    def __init__(
        self,
        tools: BrowseCompPlusTools,
        evaluator: Optional[BrowseCompPlusEvaluator] = None,
        max_turns: int = 8,
        max_tool_calls: int = 12,
        trajectory_dir: str | Path | None = None,
    ):
        self.tools = tools
        self.evaluator = evaluator or BrowseCompPlusEvaluator(mode="exact_match")
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.trajectory_dir = Path(trajectory_dir) if trajectory_dir else None
        if self.trajectory_dir:
            self.trajectory_dir.mkdir(parents=True, exist_ok=True)

        self.episode_id: Optional[str] = None
        self.query_id: Optional[str] = None
        self.question: Optional[str] = None
        self.gold_answer: Optional[str] = None
        self.actions: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.cost = EpisodeCost()
        self._t0 = 0.0
        self.done = False
        self.last_reward = 0.0
        self.last_eval: Optional[EvalResult] = None

    def reset(self, task: dict[str, Any]) -> dict[str, Any]:
        self.episode_id = str(uuid.uuid4())
        self.query_id = str(task.get("query_id") or task.get("id") or "")
        self.question = task["question"] if "question" in task else task.get("query")
        self.gold_answer = task.get("answer") or task.get("gold_answer")
        if not self.question:
            raise ValueError("task must contain question/query")
        if self.gold_answer is None:
            raise ValueError("task must contain answer for evaluation")

        self.actions = []
        self.tool_calls = []
        self.cost = EpisodeCost()
        self._t0 = time.time()
        self.done = False
        self.last_reward = 0.0
        self.last_eval = None

        prompt = format_prompt(self.question)
        obs = {
            "episode_id": self.episode_id,
            "query_id": self.query_id,
            "prompt": prompt,
            "messages": [{"role": "user", "content": prompt}],
            "tools": self.tools.tool_schemas(),
        }
        self.actions.append({"type": "reset", "query_id": self.query_id})
        return obs

    def step(self, tool_name: str, args: dict[str, Any] | str) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("episode already finished")
        if self.cost.n_search + self.cost.n_get_document >= self.max_tool_calls:
            self.done = True
            return {
                "content": "Max tool calls reached. Please provide your final answer.",
                "reward": 0.0,
                "done": True,
                "metadata": {"reason": "max_tool_calls"},
            }

        result: ToolResult = self.tools.call(tool_name, args)
        if tool_name == "search":
            self.cost.n_search += 1
        elif tool_name == "get_document":
            self.cost.n_get_document += 1

        summary = result.content[:500].replace("\n", " ")
        tc = {
            "name": result.name,
            "args": result.args,
            "result_summary": summary,
            "metadata": result.metadata,
        }
        self.tool_calls.append(tc)
        self.actions.append({"type": "tool_call", **tc})
        return {
            "content": result.content,
            "reward": 0.0,
            "done": False,
            "metadata": result.metadata,
        }

    def evaluate(self, response: str) -> EvalResult:
        assert self.question is not None and self.gold_answer is not None
        self.cost.n_turns += 1
        self.cost.wall_time_s = time.time() - self._t0
        self.cost.n_tokens = max(self.cost.n_tokens, len(response.split()))
        ev = self.evaluator.evaluate(self.question, response, self.gold_answer)
        self.last_eval = ev
        self.last_reward = ev.reward
        self.done = True
        self.actions.append(
            {
                "type": "answer",
                "response": response,
                "reward": ev.reward,
                "extracted_answer": ev.extracted_answer,
            }
        )
        return ev

    def build_trajectory(self, response: str) -> Trajectory:
        if not self.done:
            self.evaluate(response)
        assert self.episode_id and self.question is not None
        traj = Trajectory(
            episode_id=self.episode_id,
            question=self.question,
            actions=list(self.actions),
            tool_calls=list(self.tool_calls),
            response=response,
            reward=float(self.last_reward),
            cost=asdict(self.cost),
            query_id=self.query_id,
            gold_answer=self.gold_answer,
            metadata={
                "eval_mode": self.last_eval.mode if self.last_eval else None,
                "is_correct": self.last_eval.is_correct if self.last_eval else None,
                "extracted_answer": self.last_eval.extracted_answer if self.last_eval else None,
            },
        )
        return traj

    def save_trajectory(self, response: str, path: str | Path | None = None) -> Path:
        traj = self.build_trajectory(response)
        if path is None:
            if self.trajectory_dir is None:
                raise ValueError("trajectory_dir not set and path not provided")
            path = self.trajectory_dir / f"{traj.episode_id}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        # also append jsonl
        jsonl = path.with_suffix(".jsonl") if path.suffix != ".jsonl" else path
        if path.suffix == ".json":
            jsonl = self.trajectory_dir / "trajectories.jsonl" if self.trajectory_dir else path.with_suffix(".jsonl")
            with jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
        return path
