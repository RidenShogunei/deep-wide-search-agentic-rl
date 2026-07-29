"""Evaluation metrics for Phase-3 multi-agent RL."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def _mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else 0.0


def compute_eval_metrics(episode_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate accuracy / costs / spawn / depth / width."""
    if not episode_results:
        return {
            "n": 0,
            "answer_accuracy": 0.0,
            "search_cost": 0.0,
            "token_cost": 0.0,
            "spawn_count": 0.0,
            "search_depth": 0.0,
            "search_width": 0.0,
            "mean_reward": 0.0,
        }

    answer_scores = [float(e.get("answer_score", 0.0)) for e in episode_results]
    search_costs = [
        float(e.get("n_search", 0) + e.get("n_get_document", 0)) for e in episode_results
    ]
    token_costs = [float(e.get("token_cost", 0)) for e in episode_results]
    spawn_counts = [float(e.get("spawn_count", 0)) for e in episode_results]
    rewards = [float(e.get("reward", 0.0)) for e in episode_results]

    depths: list[float] = []
    widths: list[float] = []
    for e in episode_results:
        d = e.get("search_depth") or []
        w = e.get("search_width") or []
        if isinstance(d, list) and d:
            depths.append(float(statistics.mean(d)))
        else:
            depths.append(0.0)
        if isinstance(w, list) and w:
            widths.append(float(statistics.mean(w)))
        else:
            widths.append(0.0)

    return {
        "n": len(episode_results),
        "answer_accuracy": _mean(answer_scores),
        "search_cost": _mean(search_costs),
        "token_cost": _mean(token_costs),
        "spawn_count": _mean(spawn_counts),
        "search_depth": _mean(depths),
        "search_width": _mean(widths),
        "mean_reward": _mean(rewards),
    }


def write_eval_json(
    metrics: dict[str, Any],
    out_dir: str | Path,
    exp: str,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval_{exp}_{step}.json"
    payload = {"exp": exp, "step": step, **metrics}
    if extra:
        payload["extra"] = extra
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
