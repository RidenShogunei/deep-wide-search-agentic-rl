"""Optional veRL AgentLoopBase subclass (Route B3) — lives in THIS repo, not in veRL.

Registers a Main/Sub episode loop that:
  - uses LLMServerClient for generate (when running under AgentLoopManager)
  - reuses MultiAgentSearchWrapper protocol
  - puts role-split rl_steps into ``extra_fields`` for AlternatingTrainer

Does **not** perform GRPO update inside veRL. Alternating / dual-LoRA updates
stay in ``rl/alternating_trainer.py``.

Enable later via veRL config, e.g.::

  actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/agent_loop_main_sub.yaml

where the yaml points at this class's import path. No veRL source edits required.
"""

from __future__ import annotations

from typing import Any, Optional

# Soft dependency: only required when actually launching veRL AgentLoopManager.
try:
    from verl.experimental.agent_loop.agent_loop import (
        AgentLoopBase,
        AgentLoopMetrics,
        AgentLoopOutput,
        register,
    )

    _VERL_AGENT_LOOP = True
except Exception:  # pragma: no cover - veRL API moves; keep import soft
    _VERL_AGENT_LOOP = False
    AgentLoopBase = object  # type: ignore
    AgentLoopOutput = dict  # type: ignore
    AgentLoopMetrics = dict  # type: ignore

    def register(_name: str):  # type: ignore
        def deco(cls):
            return cls

        return deco


def _flatten_role_trajectory(
    episode: dict[str, Any],
) -> tuple[list[int], list[int], list[int]]:
    """Fallback single-trajectory view (Sub-heavy) for APIs that require one Output.

    Prefer consumers that read ``extra_fields['rl_steps']`` instead.
    """
    steps = episode.get("rl_steps") or []
    if not steps:
        return [], [], []
    # concatenate assistant tokens only; tool obs already excluded by response_mask
    prompt_ids = list(steps[0].get("prompt_ids") or [])
    response_ids: list[int] = []
    response_mask: list[int] = []
    for s in steps:
        ids = s.get("response_ids") or []
        mask = s.get("response_mask") or [1] * len(ids)
        response_ids.extend(ids)
        response_mask.extend(mask[: len(ids)])
    return prompt_ids, response_ids, response_mask


if _VERL_AGENT_LOOP:

    @register("main_sub_browsecomp")
    class MainSubAgentLoop(AgentLoopBase):
        """One BrowseComp-Plus Main/Sub episode per prompt.

        Construction of tools/wrapper is deferred to subclass hooks or kwargs
        from the dataset ``extra_info`` until B3 wiring is complete.
        """

        async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
            raise NotImplementedError(
                "MainSubAgentLoop.run is scaffolded for Route B3. "
                "Wire MultiAgentSearchWrapper + VerlServerBackend here; "
                "return AgentLoopOutput with extra_fields['rl_steps'] for "
                "AlternatingTrainer. See docs/ROUTE_B_VERL_BRIDGE.md."
            )

else:

    class MainSubAgentLoop:  # type: ignore[no-redef]
        """Placeholder when veRL agent_loop is unavailable."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "verl.experimental.agent_loop not available; "
                "install verl>=0.4.2 and use Route B1/B2 backends first."
            )


__all__ = ["MainSubAgentLoop", "_VERL_AGENT_LOOP"]
