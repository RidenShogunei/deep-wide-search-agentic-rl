"""Thin veRL GRPO wrapper (no custom advantage/loss math)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _truncate_pair(
    prompt_ids: list[int],
    response_ids: list[int],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Fit prompt+response into max_seq_len (keep response tail, left-truncate prompt)."""
    if max_seq_len < 2:
        max_seq_len = 2
    response_ids = list(response_ids or [])
    prompt_ids = list(prompt_ids or [])
    if len(response_ids) >= max_seq_len:
        return prompt_ids[:1] or [0], response_ids[-(max_seq_len - 1) :]
    budget = max_seq_len - len(response_ids)
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[-budget:]
    return prompt_ids, response_ids


def _shift_spans(
    spans: list[dict[str, Any]], offset: int, new_len: int
) -> list[dict[str, Any]]:
    """Map spans after dropping ``offset`` leading response tokens."""
    out: list[dict[str, Any]] = []
    for sp in spans or []:
        start = int(sp.get("start", 0)) - offset
        end = int(sp.get("end", 0)) - offset
        if end <= 0 or start >= new_len:
            continue
        start = max(0, start)
        end = min(new_len, end)
        if end > start:
            out.append(
                {
                    "start": start,
                    "end": end,
                    "step_index": int(sp.get("step_index", len(out))),
                    "r_t": float(sp.get("r_t", 0.0)),
                }
            )
    return out


def _prepare_episode_tokens(
    ep: dict[str, Any],
    *,
    max_seq_len: int,
    max_response_len: int,
) -> dict[str, Any]:
    """Truncate response/prompt; prefer keeping spans with r_t>0 when cutting.

    Idempotent: if ``_grpo_tokens_prepared`` is set, return ``ep`` unchanged so
    attach_behavior_logprobs + grpo_update do not double-truncate / wipe stats.
    """
    if ep.get("_grpo_tokens_prepared"):
        return ep

    prompt_ids = list(ep.get("prompt_ids") or [])
    ids = list(ep.get("response_ids") or [])
    mask = list(ep.get("response_mask") or [1] * len(ids))
    if len(mask) < len(ids):
        mask = mask + [1] * (len(ids) - len(mask))
    mask = mask[: len(ids)]

    orig_prompt_len = len(prompt_ids)
    orig_resp_len = len(ids)

    spans_raw = list(ep.get("search_spans") or [])
    step_rewards = list(ep.get("step_rewards") or [])
    spans: list[dict[str, Any]] = []
    for i, sp in enumerate(spans_raw):
        r = float(step_rewards[i]) if i < len(step_rewards) else float(sp.get("r_t", 0.0))
        spans.append(
            {
                "start": int(sp.get("start", 0)),
                "end": int(sp.get("end", 0)),
                "step_index": int(sp.get("step_index", i)),
                "r_t": r,
            }
        )

    offset = 0
    trunc_resp = 0.0
    if len(ids) > max_response_len:
        trunc_resp = 1.0
        pos_starts = [
            s["start"] for s in spans if s["r_t"] > 0 and s["end"] > s["start"]
        ]
        if pos_starts:
            keep_from = min(pos_starts)
            if len(ids) - keep_from <= max_response_len:
                offset = keep_from
            else:
                offset = max(0, min(keep_from, len(ids) - max_response_len))
        ids = ids[offset : offset + max_response_len]
        mask = mask[offset : offset + max_response_len]
        spans = _shift_spans(spans, offset, len(ids))
        step_rewards = [float(s["r_t"]) for s in spans]

    prompt_before = len(prompt_ids)
    resp_before_pair = len(ids)
    pre_pair_len = len(ids)
    prompt_ids, ids = _truncate_pair(prompt_ids, ids, max_seq_len)
    trunc_prompt = 1.0 if len(prompt_ids) < prompt_before else 0.0
    trunc_seq_resp = 1.0 if len(ids) < resp_before_pair else 0.0
    if len(ids) < pre_pair_len:
        # Response was right-truncated to a tail (prompt+response still too long).
        tail_off = pre_pair_len - len(ids)
        spans = _shift_spans(spans, tail_off, len(ids))
        step_rewards = [float(s["r_t"]) for s in spans]
        mask = mask[-len(ids) :]
    else:
        mask = mask[: len(ids)]

    trunc_seq = 1.0 if (trunc_prompt >= 0.5 or trunc_seq_resp >= 0.5) else 0.0
    trunc_any = 1.0 if (trunc_resp >= 0.5 or trunc_seq >= 0.5) else 0.0

    return {
        **ep,
        "prompt_ids": prompt_ids,
        "response_ids": ids,
        "response_mask": mask,
        "search_spans": spans,
        "step_rewards": step_rewards,
        "trunc_offset": float(offset),
        "trunc_resp": trunc_resp,
        "trunc_prompt": trunc_prompt,
        "trunc_seq_resp": trunc_seq_resp,
        "trunc_seq": trunc_seq,
        "trunc_any": trunc_any,
        "orig_prompt_len": float(orig_prompt_len),
        "orig_resp_len": float(orig_resp_len),
        "final_prompt_len": float(len(prompt_ids)),
        "final_resp_len": float(len(ids)),
        "_grpo_tokens_prepared": True,
    }


def _localize_advantage_row(
    advantages_row: torch.Tensor,
    response_mask_row: torch.Tensor,
    spans: list[dict[str, Any]],
    step_rewards: list[float],
    a: float,
) -> None:
    """In-place: place scalar A onto contributing search spans."""
    advantages_row.zero_()
    L = int(response_mask_row.numel())
    if not spans or not step_rewards:
        advantages_row.copy_(advantages_row.new_full((L,), a) * response_mask_row)
        return

    wrote = False
    n = min(len(spans), len(step_rewards))
    for i in range(n):
        r = float(step_rewards[i])
        sp = spans[i]
        start = max(0, int(sp.get("start", 0)))
        end = min(L, int(sp.get("end", 0)))
        if end <= start:
            continue
        if a > 0 and r > 0:
            advantages_row[start:end] = a
            wrote = True
        elif a < 0 and r <= 0:
            advantages_row[start:end] = a
            wrote = True
        elif a == 0:
            continue
    if not wrote:
        # Fallback: full broadcast so we never silently zero the gradient.
        advantages_row.copy_(advantages_row.new_full((L,), a) * response_mask_row)
    else:
        advantages_row.mul_(response_mask_row)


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


def attach_behavior_logprobs(
    model,
    tokenizer,
    episodes: list[dict[str, Any]],
    device,
    *,
    max_seq_len: int,
    max_response_len: int,
    log_prefix: str = "grpo",
) -> int:
    """Write π_behavior token logprobs onto each episode (required for real GRPO).

    Call **after rollout / before** ``grpo_update``, while weights still match
    the policy that produced ``response_ids``.
    """
    model.eval()
    n_ok = 0
    with torch.no_grad():
        for ep in episodes:
            prepared = _prepare_episode_tokens(
                ep, max_seq_len=max_seq_len, max_response_len=max_response_len
            )
            ep.clear()
            ep.update(prepared)
            prompt_ids = list(ep.get("prompt_ids") or [])
            ids = list(ep.get("response_ids") or [])
            if not ids:
                ep["old_logprobs"] = []
                continue
            # Keep real response_mask (tool pads = 0); do not force all-ones.
            if not ep.get("response_mask"):
                ep["response_mask"] = [1] * len(ids)
            lp = compute_token_logprobs(model, tokenizer, prompt_ids, ids, device)
            ep["old_logprobs"] = [float(x) for x in lp.detach().cpu().tolist()]
            n_ok += 1
            if n_ok == 1 or n_ok % 50 == 0:
                print(
                    f"[{log_prefix}] behavior_logprobs {n_ok}/{len(episodes)}",
                    flush=True,
                )
            if torch.cuda.is_available() and n_ok % 64 == 0:
                torch.cuda.empty_cache()
    print(f"[{log_prefix}] attached behavior logprobs n={n_ok}", flush=True)
    return n_ok


def _align_stored_logprobs(
    stored: Any, response_ids: list[int]
) -> list[float] | None:
    if stored is None:
        return None
    stored_list = [float(x) for x in list(stored)]
    L = len(response_ids)
    if L == 0:
        return []
    if len(stored_list) == L:
        return stored_list
    if len(stored_list) > L:
        # Prefer exact prefix match after smart truncate (we truncate from left offset).
        return stored_list[:L]
    return None


def grpo_update(
    model,
    tokenizer,
    optimizer,
    episodes: list[dict[str, Any]],
    device,
    cliprange: float = 0.2,
    max_seq_len: int = 4096,
    max_response_len: int = 2048,
    microbatch_size: int = 1,
    broadcast_outcome_advantage: bool = True,
) -> dict[str, float]:
    """One GRPO update via veRL core_algos.

    ``max_seq_len`` / ``max_response_len`` cap activations for long tool contexts.
    Train-time logprob forwards run in ``microbatch_size`` chunks (default 1) so
    DualLoRA + long prompts fit on 40GB.

    Prefer episodes with ``old_logprobs`` from ``attach_behavior_logprobs``.
    When missing, falls back to recomputing from current weights (ratio≈1; weak).
    """
    from verl.trainer.ppo.core_algos import (
        compute_grpo_outcome_advantage,
        compute_policy_loss,
    )

    if not episodes:
        return {"loss": 0.0, "mean_reward": 0.0, "n": 0}

    prepared: list[dict[str, Any]] = []
    n_with_old = 0
    n_span_localized = 0
    n_trunc_resp = 0
    n_trunc_seq = 0
    n_trunc_prompt = 0
    n_trunc_any = 0
    orig_prompt_lens: list[float] = []
    orig_resp_lens: list[float] = []
    for ep in episodes:
        row = _prepare_episode_tokens(
            ep, max_seq_len=max_seq_len, max_response_len=max_response_len
        )
        ids = row.get("response_ids") or []
        mask = row.get("response_mask") or [1] * len(ids)
        aligned_old = _align_stored_logprobs(ep.get("old_logprobs"), ids)
        if aligned_old is not None and len(aligned_old) == len(ids):
            n_with_old += 1
        row["old_logprobs"] = aligned_old
        row["response_mask"] = mask[: len(ids)]
        if float(row.get("trunc_resp") or 0) >= 0.5:
            n_trunc_resp += 1
        if float(row.get("trunc_seq") or 0) >= 0.5:
            n_trunc_seq += 1
        if float(row.get("trunc_prompt") or 0) >= 0.5:
            n_trunc_prompt += 1
        if float(row.get("trunc_any") or 0) >= 0.5:
            n_trunc_any += 1
        orig_prompt_lens.append(float(row.get("orig_prompt_len") or 0))
        orig_resp_lens.append(float(row.get("orig_resp_len") or 0))
        prepared.append(row)

    max_len = max((len(e.get("response_ids") or []) for e in prepared), default=1)
    max_len = max(max_len, 1)
    bs = len(prepared)
    response_mask = torch.zeros(bs, max_len, device=device)
    token_level_rewards = torch.zeros(bs, max_len, device=device)
    old_logprobs = torch.zeros(bs, max_len, device=device)
    index: list[Any] = []
    advantages_out: list[float] = []

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for i, ep in enumerate(prepared):
        ids = ep.get("response_ids") or []
        mask = ep.get("response_mask") or [1] * len(ids)
        L = len(ids)
        if L == 0:
            index.append(ep.get("group_id", i))
            continue
        response_mask[i, :L] = torch.tensor(mask, device=device, dtype=torch.float)
        valid = (response_mask[i] > 0).nonzero(as_tuple=False)
        if valid.numel() > 0:
            last = int(valid[-1].item())
            token_level_rewards[i, last] = float(ep.get("reward", 0.0))
        prompt_ids = ep.get("prompt_ids") or [tokenizer.bos_token_id or 0]
        stored_list = ep.get("old_logprobs")
        if stored_list is not None and len(stored_list) == L:
            old_logprobs[i, :L] = torch.tensor(
                stored_list, device=device, dtype=torch.float
            )
        else:
            # Fallback: same-weight recompute → logged pre-KL≈0 (weak learning).
            lp = compute_token_logprobs(model, tokenizer, prompt_ids, ids, device)
            old_logprobs[i, : lp.numel()] = lp.detach()
        index.append(ep.get("group_id", i))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    advantages, _returns = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=np.array(index),
        norm_adv_by_std_in_grpo=True,
    )

    # Broadcast / localize outcome advantage across response tokens.
    # IMPORTANT: clone scalar A before zeroing the row — ``advantages[i, last]``
    # is a view; in-place zero_() would clear A itself.
    if broadcast_outcome_advantage:
        for i in range(bs):
            valid = (response_mask[i] > 0).nonzero(as_tuple=False)
            if valid.numel() == 0:
                continue
            last = int(valid[-1].item())
            a = float(advantages[i, last].detach().cpu())
            spans = list(prepared[i].get("search_spans") or [])
            step_rewards = list(prepared[i].get("step_rewards") or [])
            if spans and step_rewards:
                _localize_advantage_row(
                    advantages[i], response_mask[i], spans, step_rewards, a
                )
                n_span_localized += 1
            else:
                advantages[i].zero_()
                advantages[i] = advantages.new_full(
                    advantages[i].shape, a
                ) * response_mask[i]

    for i in range(bs):
        valid = (response_mask[i] > 0).nonzero(as_tuple=False)
        if valid.numel() > 0:
            last = int(valid[-1].item())
            advantages_out.append(float(advantages[i, last].detach().cpu()))
            episodes[i]["advantages"] = float(advantages[i, last].detach().cpu())
        else:
            advantages_out.append(0.0)
            episodes[i]["advantages"] = 0.0

    _gc_on = False
    try:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            _gc_on = True
    except Exception:
        _gc_on = False

    model.train()
    optimizer.zero_grad(set_to_none=True)
    mb = max(1, int(microbatch_size))
    loss_vals: list[float] = []
    kl_vals: list[float] = []
    n_valid = max(1, sum(1 for ep in prepared if ep.get("response_ids")))

    for start in range(0, bs, mb):
        chunk = list(range(start, min(bs, start + mb)))
        chunk_logprobs = torch.zeros(len(chunk), max_len, device=device)
        chunk_old = torch.zeros(len(chunk), max_len, device=device)
        chunk_adv = torch.zeros(len(chunk), max_len, device=device)
        chunk_mask = torch.zeros(len(chunk), max_len, device=device)
        any_valid = False
        for j, i in enumerate(chunk):
            ep = prepared[i]
            ids = ep.get("response_ids") or []
            if not ids:
                continue
            any_valid = True
            prompt_ids = ep.get("prompt_ids") or [tokenizer.bos_token_id or 0]
            input_ids = torch.tensor(
                [prompt_ids + ids], device=device, dtype=torch.long
            )
            logits = model(input_ids=input_ids).logits
            shift_logits = logits[0, len(prompt_ids) - 1 : -1, :]
            logprobs = torch.log_softmax(shift_logits, dim=-1)
            resp = torch.tensor(ids, device=device, dtype=torch.long)
            n = min(resp.numel(), logprobs.size(0), max_len)
            chunk_logprobs[j, :n] = logprobs[
                torch.arange(n, device=device), resp[:n]
            ]
            chunk_old[j] = old_logprobs[i]
            chunk_adv[j] = advantages[i]
            chunk_mask[j] = response_mask[i]
            del logits, shift_logits, logprobs, input_ids
        if not any_valid:
            continue
        pg_out = compute_policy_loss(
            old_log_prob=chunk_old,
            log_prob=chunk_logprobs,
            advantages=chunk_adv,
            response_mask=chunk_mask,
            cliprange=cliprange,
            loss_agg_mode="token-mean",
        )
        loss = pg_out[0] if isinstance(pg_out, tuple) else pg_out
        with torch.no_grad():
            delta = (chunk_logprobs - chunk_old).abs()
            kl_vals.append(
                float(
                    ((delta * chunk_mask).sum() / chunk_mask.sum().clamp_min(1.0))
                    .detach()
                    .cpu()
                )
            )
        (loss * (len(chunk) / n_valid)).backward()
        loss_vals.append(float(loss.detach().cpu()))
        del chunk_logprobs, chunk_old, chunk_adv, chunk_mask, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu()
    )
    optimizer.step()

    # Post-step KL vs frozen behavior old_logprobs
    kl_post_vals: list[float] = []
    model.eval()
    with torch.no_grad():
        for ep, i in zip(prepared, range(bs)):
            ids = ep.get("response_ids") or []
            if not ids:
                continue
            prompt_ids = ep.get("prompt_ids") or [tokenizer.bos_token_id or 0]
            lp = compute_token_logprobs(model, tokenizer, prompt_ids, ids, device)
            L = min(lp.numel(), max_len)
            if L == 0:
                continue
            mask = response_mask[i, :L]
            delta = (lp[:L] - old_logprobs[i, :L]).abs()
            kl_post_vals.append(
                float((delta * mask).sum() / mask.sum().clamp_min(1.0).cpu())
            )
            if torch.cuda.is_available() and (i + 1) % 32 == 0:
                torch.cuda.empty_cache()

    if _gc_on:
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "loss": float(np.mean(loss_vals)) if loss_vals else 0.0,
        "mean_reward": float(np.mean([float(e.get("reward", 0.0)) for e in episodes])),
        "mean_advantage": float(np.mean(advantages_out)) if advantages_out else 0.0,
        "mean_abs_advantage": float(np.mean(np.abs(advantages_out)))
        if advantages_out
        else 0.0,
        "grad_norm": grad_norm,
        "approx_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
        "approx_kl_post": float(np.mean(kl_post_vals)) if kl_post_vals else 0.0,
        "frac_with_old_logprobs": float(n_with_old) / float(max(1, bs)),
        "n": float(bs),
        "max_seq_len": float(max_seq_len),
        "max_response_len": float(max_response_len),
        "microbatch_size": float(mb),
        "broadcast_outcome_advantage": float(1.0 if broadcast_outcome_advantage else 0.0),
        "frac_span_localized": float(n_span_localized) / float(max(1, bs)),
        "frac_trunc_resp": float(n_trunc_resp) / float(max(1, bs)),
        "frac_trunc_seq": float(n_trunc_seq) / float(max(1, bs)),
        "frac_trunc_prompt": float(n_trunc_prompt) / float(max(1, bs)),
        "frac_trunc_any": float(n_trunc_any) / float(max(1, bs)),
        "mean_orig_prompt_len": float(np.mean(orig_prompt_lens))
        if orig_prompt_lens
        else 0.0,
        "mean_orig_resp_len": float(np.mean(orig_resp_lens)) if orig_resp_lens else 0.0,
        "max_orig_prompt_len": float(max(orig_prompt_lens)) if orig_prompt_lens else 0.0,
        "max_orig_resp_len": float(max(orig_resp_lens)) if orig_resp_lens else 0.0,
    }
