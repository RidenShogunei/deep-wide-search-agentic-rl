"""Simple Phase-3 reward: answer_score - lambda * cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RewardBreakdown:
    answer_score: float
    cost: float
    reward: float
    n_search: int
    n_get_document: int
    spawn_count: int


def compute_episode_reward(
    answer_score: float,
    n_search: int = 0,
    n_get_document: int = 0,
    spawn_count: int = 0,
    lambda_cost: float = 0.05,
    cost_norm: float = 10.0,
) -> RewardBreakdown:
    """R = answer_score - lambda_cost * cost.

    cost = (n_search + n_get_document) / cost_norm
    spawn_count is recorded but not used in cost for Phase-3 simplicity
    (search/browse already capture tool spend).
    """
    raw_tools = float(n_search + n_get_document)
    cost = raw_tools / max(cost_norm, 1e-6)
    reward = float(answer_score) - float(lambda_cost) * cost
    return RewardBreakdown(
        answer_score=float(answer_score),
        cost=cost,
        reward=reward,
        n_search=int(n_search),
        n_get_document=int(n_get_document),
        spawn_count=int(spawn_count),
    )


def cost_from_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[int, int]:
    n_search = sum(1 for c in tool_calls if c.get("name") == "search")
    n_get = sum(1 for c in tool_calls if c.get("name") == "get_document")
    return n_search, n_get
