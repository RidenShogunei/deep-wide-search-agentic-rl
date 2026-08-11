"""RL trajectory buffer: role-split episodes for GRPO."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def steps_to_role_episodes(
    episode_result: dict[str, Any],
    group_id: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Convert wrapper run result into main/sub GRPO episode dicts.

    Expects episode_result['rl_steps'] list with token fields.
    """
    out: dict[str, list[dict[str, Any]]] = {"main": [], "sub": []}
    reward = float(episode_result.get("reward", 0.0))
    for step in episode_result.get("rl_steps") or []:
        role = step.get("role")
        if role not in out:
            continue
        resp = step.get("response_ids") or []
        if not resp:
            continue
        mask = step.get("response_mask") or [1] * len(resp)
        row = {
            "episode_id": episode_result.get("episode_id"),
            "role": role,
            "agent_id": step.get("agent_id"),
            "round_id": step.get("round_id"),
            "policy_version": step.get("policy_version"),
            "prompt_ids": step.get("prompt_ids") or [],
            "response_ids": resp,
            "response_mask": mask,
            "reward": reward,
            "group_id": group_id,
            "advantages": step.get("advantages"),
        }
        if step.get("old_logprobs") is not None:
            row["old_logprobs"] = step.get("old_logprobs")
        if step.get("search_spans") is not None:
            row["search_spans"] = step.get("search_spans")
        if step.get("step_rewards") is not None:
            row["step_rewards"] = step.get("step_rewards")
        if step.get("episode_progress") is not None:
            row["episode_progress"] = step.get("episode_progress")
        out[role].append(row)
    return out


def merge_role_batches(
    batches: list[dict[str, list[dict[str, Any]]]],
) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in batches:
        for role, eps in b.items():
            merged[role].extend(eps)
    return dict(merged)
