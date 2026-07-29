"""veRL reward function bridge for BrowseComp-Plus."""

from __future__ import annotations

from typing import Any

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator


_evaluator = BrowseCompPlusEvaluator(mode="exact_match")


def compute_score(
    data_source: str = None,
    solution_str: str = "",
    ground_truth: str = "",
    extra_info: dict | None = None,
    **kwargs,
) -> float:
    """veRL-compatible reward function.

    Configured via ``custom_reward_function.path`` / ``.name``.
    """
    extra_info = extra_info or {}
    question = extra_info.get("question") or kwargs.get("question") or ""
    gold = ground_truth or extra_info.get("answer") or ""
    if not gold:
        return 0.0
    result = _evaluator.evaluate(question=question, response=solution_str, gold_answer=str(gold))
    return float(result.reward)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    scores = []
    for ds, sol, gt, info in zip(data_sources, solution_strs, ground_truths, extra_infos):
        scores.append(compute_score(ds, sol, gt, info, **kwargs))
    return scores
