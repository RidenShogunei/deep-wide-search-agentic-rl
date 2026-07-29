"""BrowseComp-Plus single-agent loop for veRL AgentLoopBase.

Falls back to a local in-process loop used by ``train.py`` smoke when veRL
AgentLoop wiring is unavailable, while remaining compatible with veRL's
``AgentLoopBase`` interface when imported inside a veRL worker.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.adapter import BrowseCompPlusEnvAdapter
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools

logger = logging.getLogger(__name__)

# Optional veRL imports — only required inside veRL workers
try:
    from verl.experimental.agent_loop.agent_loop import (  # type: ignore
        AgentLoopBase,
        AgentLoopMetrics,
        AgentLoopOutput,
        register,
    )

    _HAS_VERL = True
except Exception:  # pragma: no cover
    _HAS_VERL = False

    class AgentLoopBase:  # type: ignore
        pass

    def register(name: str):  # type: ignore
        def deco(cls):
            return cls

        return deco

    class AgentLoopOutput:  # type: ignore
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class AgentLoopMetrics:  # type: ignore
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)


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
    """In-process Question→Search→Browse→Answer loop for smoke / standalone train."""

    def __init__(
        self,
        tools: BrowseCompPlusTools,
        generate_fn,
        evaluator: Optional[BrowseCompPlusEvaluator] = None,
        max_turns: int = 6,
        trajectory_dir: str | Path | None = None,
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
            # mark model tokens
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
                # force a search on first turn if model didn't tool-call
                if turn == 0:
                    calls = [{"name": "search", "arguments": {"query": task["question"][:180]}}]
                else:
                    final_response = text
                    break

            for call in calls:
                name = call["name"]
                args = call.get("arguments") or {}
                step_out = env.step(name, args)
                tool_msg = {"role": "tool", "name": name, "content": step_out["content"]}
                messages.append(tool_msg)
                # tool tokens masked out for policy loss
                tool_toks = gen.get("tokenize_fn", lambda s: list(range(min(32, max(1, len(s) // 4)))))(
                    step_out["content"]
                )
                if isinstance(tool_toks, list):
                    response_ids.extend(tool_toks)
                    response_mask.extend([0] * len(tool_toks))

        if not final_response:
            # last generate without tools to force answer
            gen = self.generate_fn(messages + [{"role": "user", "content": "Now provide your final answer in the required format."}], None)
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


if _HAS_VERL:

    @register("browsecomp_plus_agent")
    class BrowseCompPlusAgentLoop(AgentLoopBase):
        """veRL-registered agent loop for BrowseComp-Plus."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            env_cfg = self.config.get("browsecomp_plus", {})
            root = Path(env_cfg.get("repo_root", str(ROOT)))
            index_path = env_cfg.get("index_path", str(root / "indexes" / "bm25"))
            bc_root = env_cfg.get(
                "browsecomp_plus_root", str(root / "third_party" / "BrowseComp-Plus")
            )
            self._tools = BrowseCompPlusTools.from_bm25(
                index_path=index_path,
                browsecomp_plus_root=bc_root,
                k=int(env_cfg.get("top_k", 5)),
            )
            self._max_turns = int(env_cfg.get("max_turns", 6))
            self._traj_dir = env_cfg.get("trajectory_dir", str(root / "trajectories"))

        async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
            extra = kwargs.get("extra_info") or {}
            if isinstance(extra, list):
                # batched field — take first
                extra = extra[0] if extra else {}
            question = extra.get("question") or ""
            answer = extra.get("answer") or (kwargs.get("reward_model") or {}).get("ground_truth")
            query_id = extra.get("query_id")
            raw_prompt = kwargs.get("raw_prompt") or kwargs.get("prompt")
            if not question and raw_prompt:
                # best-effort extract
                if isinstance(raw_prompt, list) and raw_prompt:
                    question = raw_prompt[0].get("content", "")
            task = {"query_id": query_id, "question": question, "answer": answer}

            env = BrowseCompPlusEnvAdapter(
                tools=self._tools,
                evaluator=BrowseCompPlusEvaluator(mode="exact_match"),
                max_turns=self._max_turns,
                trajectory_dir=self._traj_dir,
            )
            obs = env.reset(task)
            messages = list(obs["messages"])
            tools = obs["tools"]

            metrics = AgentLoopMetrics()
            prompt_ids = await self.apply_chat_template(messages, tools=tools)
            response_ids: list[int] = []
            response_mask: list[int] = []
            final_text = ""

            for turn in range(self._max_turns):
                output = await self.server_manager.generate(
                    request_id=env.episode_id,
                    prompt_ids=prompt_ids + response_ids,
                    sampling_params=sampling_params,
                )
                # output API may vary across verl versions
                if hasattr(output, "token_ids"):
                    new_ids = list(output.token_ids)
                    text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                elif isinstance(output, dict):
                    new_ids = list(output.get("token_ids") or output.get("response_ids") or [])
                    text = output.get("text") or self.tokenizer.decode(new_ids, skip_special_tokens=True)
                else:
                    new_ids = list(getattr(output, "response_ids", []) or [])
                    text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

                response_ids.extend(new_ids)
                response_mask.extend([1] * len(new_ids))
                messages.append({"role": "assistant", "content": text})

                calls = parse_tool_calls(text)
                if looks_like_final_answer(text) and not calls:
                    final_text = text
                    break
                if not calls:
                    final_text = text
                    break

                for call in calls:
                    step_out = env.step(call["name"], call.get("arguments") or {})
                    messages.append(
                        {"role": "tool", "name": call["name"], "content": step_out["content"]}
                    )
                # re-tokenize tool-augmented messages as continuation prompt length proxy
                tool_ids = await self.apply_chat_template(messages, tools=tools)
                # append only delta as masked tokens
                delta = tool_ids[len(prompt_ids) + len([i for i, m in enumerate(response_mask) if True]) :]
                # simpler: encode tool content only
                for call in calls:
                    # already stepped; encode last tool message
                    pass
                last_tool = messages[-1]["content"]
                tool_tok = self.tokenizer.encode(last_tool, add_special_tokens=False)[:512]
                response_ids.extend(tool_tok)
                response_mask.extend([0] * len(tool_tok))

            if not final_text:
                final_text = messages[-1]["content"] if messages else ""

            ev = env.evaluate(final_text)
            env.save_trajectory(final_text)
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=response_mask,
                reward_score=float(ev.reward),
                num_turns=env.cost.n_turns,
                metrics=metrics,
                extra_fields={
                    "episode_id": env.episode_id,
                    "query_id": env.query_id,
                    "tool_calls": env.tool_calls,
                },
            )

else:
    class BrowseCompPlusAgentLoop:  # type: ignore
        """Placeholder when veRL is not installed."""

        pass
