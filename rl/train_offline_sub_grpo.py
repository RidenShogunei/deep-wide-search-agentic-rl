#!/usr/bin/env python3
"""Offline Sub-only GRPO using veRL core_algos (no online rollout).

Loads fixed episodes from ``data/bc/sub_offline_grpo_episodes.jsonl``,
tokenizes prompt/response, updates Sub LoRA via ``rl.grpo_verl.grpo_update``.

Example:
  CUDA_VISIBLE_DEVICES=4 python -u rl/train_offline_sub_grpo.py \\
    --config configs/exp_offline_sub_grpo.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_agent.dual_lora import DualLoRAModel  # noqa: E402
from rl.grpo_verl import attach_behavior_logprobs, grpo_update  # noqa: E402


def _chat_kwargs(tokenizer) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        kw["enable_thinking"] = False
    except TypeError:
        pass
    return kw


def _as_id_list(x: Any) -> list[int]:
    if x is None:
        return []
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().tolist()
    if isinstance(x, str):
        return []
    if isinstance(x, dict):
        x = x.get("input_ids") or x.get("input_id") or []
    if hasattr(x, "tolist") and not isinstance(x, (list, tuple)):
        x = x.tolist()
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple)):
        x = x[0]
    out: list[int] = []
    for t in list(x):
        if isinstance(t, bool):
            continue
        if isinstance(t, (int, float)):
            out.append(int(t))
        else:
            # bail if non-int (e.g. char from str)
            return []
    return out


def tokenize_episode(
    tokenizer,
    ep: dict[str, Any],
    *,
    max_prompt_len: int = 1024,
    max_response_len: int = 256,
) -> dict[str, Any] | None:
    prefix = list(ep.get("prompt_messages") or [])
    resp_text = str(ep.get("response_text") or "")
    if not prefix or not resp_text:
        return None
    tmpl = _chat_kwargs(tokenizer)
    try:
        raw = tokenizer.apply_chat_template(
            prefix,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,
            **tmpl,
        )
    except Exception:
        try:
            text = tokenizer.apply_chat_template(
                prefix,
                tokenize=False,
                add_generation_prompt=True,
                **tmpl,
            )
            raw = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            return None
    prompt_ids = _as_id_list(raw)
    if not prompt_ids:
        try:
            text = tokenizer.apply_chat_template(
                prefix,
                tokenize=False,
                add_generation_prompt=True,
                **tmpl,
            )
            prompt_ids = _as_id_list(
                tokenizer.encode(str(text), add_special_tokens=False)
            )
        except Exception:
            return None
    if not prompt_ids:
        return None
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    response_ids = _as_id_list(
        tokenizer.encode(resp_text, add_special_tokens=False)
    )[:max_response_len]
    if not response_ids:
        return None
    return {
        "prompt_ids": prompt_ids,
        "response_ids": response_ids,
        "response_mask": [1] * len(response_ids),
        "reward": float(ep.get("reward") or 0.0),
        "group_id": str(ep.get("group_id") or ep.get("query_id")),
        "query_id": str(ep.get("query_id")),
        "kind": ep.get("kind"),
        "teacher": ep.get("teacher"),
    }


def load_tokenized(
    path: Path,
    tokenizer,
    *,
    max_prompt_len: int,
    max_response_len: int,
    max_episodes: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if max_episodes is not None and len(rows) >= max_episodes:
                break
            if not line.strip():
                continue
            ep = json.loads(line)
            tok = tokenize_episode(
                tokenizer,
                ep,
                max_prompt_len=max_prompt_len,
                max_response_len=max_response_len,
            )
            if tok:
                rows.append(tok)
    return rows


def iter_group_batches(
    episodes: list[dict[str, Any]], *, groups_per_step: int, seed: int
):
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        by[str(e["group_id"])].append(e)
    keys = [k for k, v in by.items() if len(v) >= 2]
    rng = random.Random(seed)
    rng.shuffle(keys)
    for i in range(0, len(keys), groups_per_step):
        chunk = keys[i : i + groups_per_step]
        batch: list[dict[str, Any]] = []
        for k in chunk:
            batch.extend(by[k])
        if batch:
            yield batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    device = str(cfg.get("device", "cuda:0"))
    model_name = cfg.get("model_name_or_path") or cfg.get("model_path") or "Qwen/Qwen3.5-9B"
    data_path = ROOT / cfg["data_path"]
    out_dir = ROOT / cfg.get("output_dir", "checkpoints/bc_sub_offline_grpo")
    sub_init = ROOT / cfg.get("sub_adapter", "checkpoints/bc_sub_multihop")

    print(
        f"[offline_grpo] model={model_name} data={data_path} "
        f"init_sub={sub_init} out={out_dir} device={device}"
    )

    dual = DualLoRAModel(
        model_path=model_name,
        device=device,
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    dual.load_adapter("sub", sub_init)
    dual.set_adapter("sub")
    # Ensure Sub LoRA is trainable (load_adapter defaults may freeze)
    try:
        dual.model.set_adapter("sub")
    except Exception:
        pass
    n_train = 0
    for n, p in dual.model.named_parameters():
        want = "lora" in n.lower() and (
            ".sub." in n or n.endswith(".sub") or "sub" in n.split(".")
        )
        # Fallback: if only one active adapter, all lora params
        if "lora" in n.lower() and dual.model.active_adapter in (["sub"], "sub"):
            want = True
        p.requires_grad = bool(want)
        if p.requires_grad:
            n_train += 1
    if n_train == 0:
        for n, p in dual.model.named_parameters():
            if "lora" in n.lower():
                p.requires_grad = True
                n_train += 1
    print(f"[offline_grpo] trainable_tensors={n_train}")

    tokenizer = dual.tokenizer
    if hasattr(tokenizer, "truncation_side"):
        tokenizer.truncation_side = "left"

    max_prompt = int(cfg.get("max_prompt_len", 1024))
    max_resp = int(cfg.get("max_response_len", 256))
    episodes = load_tokenized(
        data_path,
        tokenizer,
        max_prompt_len=max_prompt,
        max_response_len=max_resp,
        max_episodes=cfg.get("max_episodes"),
    )
    print(f"[offline_grpo] tokenized_episodes={len(episodes)}")
    if len(episodes) < 4:
        raise SystemExit("too few episodes")

    opt = torch.optim.AdamW(
        [p for p in dual.model.parameters() if p.requires_grad],
        lr=float(cfg.get("learning_rate", 1e-5)),
    )

    epochs = int(cfg.get("epochs", 3))
    groups_per_step = int(cfg.get("groups_per_step", 8))
    grpo_max_seq = int(cfg.get("grpo_max_seq_len", 768))
    grpo_max_resp = int(cfg.get("grpo_max_response_len", 256))
    microbatch = int(cfg.get("grpo_microbatch_size", 1))
    seed = int(cfg.get("seed", 0))

    history: list[dict[str, Any]] = []
    step = 0
    refresh_old_each_epoch = bool(cfg.get("refresh_old_logprobs_each_epoch", True))
    for ep in range(epochs):
        if ep == 0 or refresh_old_each_epoch:
            dual.set_adapter("sub")
            attach_behavior_logprobs(
                dual.model,
                tokenizer,
                episodes,
                dual.device,
                max_seq_len=grpo_max_seq,
                max_response_len=grpo_max_resp,
                log_prefix="offline_grpo",
            )
        losses = []
        rewards = []
        kls = []
        grads = []
        abs_advs = []
        for batch in iter_group_batches(
            episodes, groups_per_step=groups_per_step, seed=seed + ep
        ):
            dual.set_adapter("sub")
            metrics = grpo_update(
                dual.model,
                tokenizer,
                opt,
                batch,
                dual.device,
                max_seq_len=grpo_max_seq,
                max_response_len=grpo_max_resp,
                microbatch_size=microbatch,
            )
            step += 1
            losses.append(float(metrics.get("loss") or 0.0))
            rewards.append(float(metrics.get("mean_reward") or 0.0))
            kls.append(float(metrics.get("approx_kl") or 0.0))
            grads.append(float(metrics.get("grad_norm") or 0.0))
            abs_advs.append(float(metrics.get("mean_abs_advantage") or 0.0))
            if step % 5 == 0 or step == 1:
                print(
                    f"[offline_grpo] ep={ep} step={step} "
                    f"loss={metrics.get('loss'):.6g} "
                    f"R={metrics.get('mean_reward'):.4f} "
                    f"|A|={metrics.get('mean_abs_advantage'):.4f} "
                    f"kl={metrics.get('approx_kl'):.6g} "
                    f"kl_post={metrics.get('approx_kl_post'):.6g} "
                    f"gn={metrics.get('grad_norm'):.4f} "
                    f"n={metrics.get('n')}"
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        hist = {
            "epoch": ep,
            "mean_loss": sum(losses) / max(1, len(losses)),
            "mean_reward": sum(rewards) / max(1, len(rewards)),
            "mean_approx_kl": sum(kls) / max(1, len(kls)),
            "mean_grad_norm": sum(grads) / max(1, len(grads)),
            "mean_abs_advantage": sum(abs_advs) / max(1, len(abs_advs)),
            "n_steps": len(losses),
        }
        history.append(hist)
        print(f"[offline_grpo] epoch_done {hist}")

    dual.save_adapter(
        "sub",
        out_dir,
        extra_meta={
            "steps": step,
            "history": history,
            "data_path": str(data_path),
            "init_adapter": str(sub_init),
            "algorithm": "verl_grpo_offline",
        },
    )
    summary = {
        "output_dir": str(out_dir),
        "steps": step,
        "history": history,
        "n_episodes": len(episodes),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_offline_grpo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (ROOT / "outputs" / "train_offline_sub_grpo_summary.json").parent.mkdir(
        parents=True, exist_ok=True
    )
    (ROOT / "outputs" / "train_offline_sub_grpo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("OFFLINE_SUB_GRPO_OK", json.dumps(summary))


if __name__ == "__main__":
    main()
