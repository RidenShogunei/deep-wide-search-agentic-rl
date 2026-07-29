"""Thin veRL GRPO wrapper (no custom advantage/loss math)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def compute_token_logprobs(
    model, tokenizer, prompt_ids: list[int], response_ids: list[int], device
) -> torch.Tensor:
    if not response_ids:
        return torch.zeros(0, device=device)
    input_ids = torch.tensor([prompt_ids + response_ids], device=device, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    shift_logits = logits[0, len(prompt_ids) - 1 : -1, :]
    logprobs = torch.log_softmax(shift_logits, dim=-1)
    resp = torch.tensor(response_ids, device=device, dtype=torch.long)
    n = min(resp.numel(), logprobs.size(0))
    return logprobs[torch.arange(n, device=device), resp[:n]]


def grpo_update(
    model,
    tokenizer,
    optimizer,
    episodes: list[dict[str, Any]],
    device,
    cliprange: float = 0.2,
) -> dict[str, float]:
    """One GRPO update via veRL core_algos."""
    from verl.trainer.ppo.core_algos import (
        compute_grpo_outcome_advantage,
        compute_policy_loss,
    )

    if not episodes:
        return {"loss": 0.0, "mean_reward": 0.0, "n": 0}

    max_len = max((len(e.get("response_ids") or []) for e in episodes), default=1)
    max_len = max(max_len, 1)
    bs = len(episodes)
    response_mask = torch.zeros(bs, max_len, device=device)
    token_level_rewards = torch.zeros(bs, max_len, device=device)
    old_logprobs = torch.zeros(bs, max_len, device=device)
    index: list[Any] = []
    advantages_out: list[float] = []

    for i, ep in enumerate(episodes):
        ids = (ep.get("response_ids") or [])[:max_len]
        mask = ep.get("response_mask") or [1] * len(ids)
        mask = mask[: len(ids)]
        L = len(ids)
        if L == 0:
            index.append(ep.get("group_id", i))
            advantages_out.append(0.0)
            continue
        response_mask[i, :L] = torch.tensor(mask, device=device, dtype=torch.float)
        valid = (response_mask[i] > 0).nonzero(as_tuple=False)
        if valid.numel() > 0:
            last = int(valid[-1].item())
            token_level_rewards[i, last] = float(ep.get("reward", 0.0))
        prompt_ids = ep.get("prompt_ids") or [tokenizer.bos_token_id or 0]
        lp = compute_token_logprobs(model, tokenizer, prompt_ids, ids, device)
        old_logprobs[i, : lp.numel()] = lp.detach()
        index.append(ep.get("group_id", i))

    advantages, _returns = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=np.array(index),
        norm_adv_by_std_in_grpo=True,
    )

    for i in range(bs):
        valid = (response_mask[i] > 0).nonzero(as_tuple=False)
        if valid.numel() > 0:
            last = int(valid[-1].item())
            advantages_out.append(float(advantages[i, last].detach().cpu()))
            episodes[i]["advantages"] = float(advantages[i, last].detach().cpu())
        else:
            advantages_out.append(0.0)
            episodes[i]["advantages"] = 0.0

    cur_logprobs = torch.zeros(bs, max_len, device=device)
    model.train()
    for i, ep in enumerate(episodes):
        ids = (ep.get("response_ids") or [])[:max_len]
        if not ids:
            continue
        prompt_ids = ep.get("prompt_ids") or [tokenizer.bos_token_id or 0]
        input_ids = torch.tensor([prompt_ids + ids], device=device, dtype=torch.long)
        logits = model(input_ids=input_ids).logits
        shift_logits = logits[0, len(prompt_ids) - 1 : -1, :]
        logprobs = torch.log_softmax(shift_logits, dim=-1)
        resp = torch.tensor(ids, device=device, dtype=torch.long)
        n = min(resp.numel(), logprobs.size(0), max_len)
        cur_logprobs[i, :n] = logprobs[torch.arange(n, device=device), resp[:n]]

    pg_out = compute_policy_loss(
        old_log_prob=old_logprobs,
        log_prob=cur_logprobs,
        advantages=advantages,
        response_mask=response_mask,
        cliprange=cliprange,
        loss_agg_mode="token-mean",
    )
    loss = pg_out[0] if isinstance(pg_out, tuple) else pg_out

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        "loss": float(loss.detach().cpu()),
        "mean_reward": float(np.mean([float(e.get("reward", 0.0)) for e in episodes])),
        "mean_advantage": float(np.mean(advantages_out)) if advantages_out else 0.0,
        "n": float(bs),
    }
