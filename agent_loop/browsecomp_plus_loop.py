"""BrowseComp-Plus in-process single-agent loop (used by ``train.py`` / single-exp RL)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.adapter import BrowseCompPlusEnvAdapter
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_FUNC_CALL_RE = re.compile(
    r'\{"name"\s*:\s*"(search|get_document)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}',
    re.DOTALL,
)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse tool calls from model text (Qwen-style or JSON)."""
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name")
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if name:
                calls.append({"name": name, "arguments": args})
        except Exception:
            continue
    if calls:
        return calls
    for m in _FUNC_CALL_RE.finditer(text or ""):
        try:
            args = json.loads(m.group(2))
            calls.append({"name": m.group(1), "arguments": args})
        except Exception:
            continue
    return calls


def looks_like_final_answer(text: str) -> bool:
    return bool(re.search(r"(?im)^\s*Exact Answer\s*:", text or ""))


class LocalToolAgentRunner:
    """In-process Question → Search → Browse → Answer loop."""

    def __init__(
        self,
        tools: BrowseCompPlusTools,
        generate_fn,
        evaluator: BrowseCompPlusEvaluator | None = None,
        max_turns: int = 6,
        trajectory_dir: str = "trajectories",
    ):
        self.tools = tools
        self.generate_fn = generate_fn
        self.evaluator = evaluator or BrowseCompPlusEvaluator(mode="exact_match")
        self.max_turns = max_turns
        self.trajectory_dir = trajectory_dir

    def run_episode(self, task: dict[str, Any]) -> dict[str, Any]:
        env = BrowseCompPlusEnvAdapter(
            tools=self.tools,
            evaluator=self.evaluator,
            max_turns=self.max_turns,
            trajectory_dir=self.trajectory_dir,
        )
        obs = env.reset(task)
        messages = list(obs["messages"])
        tools_schema = obs["tools"]
        final_response = ""
        prompt_ids: list[int] = []
        response_ids: list[int] = []
        response_mask: list[int] = []

        for turn in range(self.max_turns):
            env.cost.n_turns = turn + 1
            gen = self.generate_fn(messages, tools_schema)
            text = gen.get("text") or ""
            ids = gen.get("token_ids") or []
            response_ids.extend(ids)
            response_mask.extend([1] * len(ids))
            if not prompt_ids and gen.get("prompt_ids"):
                prompt_ids = list(gen["prompt_ids"])

            messages.append({"role": "assistant", "content": text})
            env.actions.append({"type": "assistant", "content": text[:2000]})

            calls = parse_tool_calls(text)
            if not calls and looks_like_final_answer(text):
                final_response = text
                break

            if not calls:
                if turn == 0:
                    calls = [
                        {
                            "name": "search",
                            "arguments": {"query": task["question"][:180]},
                        }
                    ]
                else:
                    final_response = text
                    break

            for call in calls:
                name = call["name"]
                args = call.get("arguments") or {}
                step_out = env.step(name, args)
                tool_msg = {"role": "tool", "name": name, "content": step_out["content"]}
                messages.append(tool_msg)
                tool_toks = gen.get(
                    "tokenize_fn",
                    lambda s: list(range(min(32, max(1, len(s) // 4)))),
                )(step_out["content"])
                if isinstance(tool_toks, list):
                    response_ids.extend(tool_toks)
                    response_mask.extend([0] * len(tool_toks))

        if not final_response:
            gen = self.generate_fn(
                messages
                + [
                    {
                        "role": "user",
                        "content": "Now provide your final answer in the required format.",
                    }
                ],
                None,
            )
            final_response = gen.get("text") or ""
            ids = gen.get("token_ids") or []
            response_ids.extend(ids)
            response_mask.extend([1] * len(ids))
            messages.append({"role": "assistant", "content": final_response})

        ev = env.evaluate(final_response)
        traj_path = env.save_trajectory(final_response)
        return {
            "episode_id": env.episode_id,
            "reward": ev.reward,
            "response": final_response,
            "trajectory_path": str(traj_path),
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "num_turns": env.cost.n_turns,
            "tool_calls": env.tool_calls,
            "cost": env.cost.__dict__,
            "messages": messages,
        }
