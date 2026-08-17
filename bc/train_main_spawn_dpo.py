#!/usr/bin/env python3
"""Lightweight DPO for Main SPAWN preferences (no TRL dependency).

Loss: -logsigmoid(beta * (logp_chosen - logp_rejected)) on assistant tokens only.
Hot-start: checkpoints/bc_main.

Example:
  CUDA_VISIBLE_DEVICES=0 python bc/train_main_spawn_dpo.py \\
    --config configs/bc_main_spawn_dpo.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _chat_kwargs(tok) -> dict[str, Any]:
    try:
        tok.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {"enable_thinking": False}
    except TypeError:
        return {}


def _apply_chat(tok, messages: list[dict[str, Any]]) -> str:
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, **_chat_kwargs(tok)
    )


class PrefDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int = 2048):
        self.rows = []
        with path.open() as f:
            for line in f:
                self.rows.append(json.loads(line))
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "chosen": r["messages_chosen"],
            "rejected": r["messages_rejected"],
            "query_id": r.get("query_id"),
        }


def _token_logprob_sum(model, tokenizer, messages: list[dict[str, Any]], max_length: int, device):
    """Sum logprobs of assistant continuation tokens."""
    # prompt = messages[:-1]; full = all messages
    prompt_msgs = messages[:-1]
    full_text = _apply_chat(tokenizer, messages)
    prompt_text = _apply_chat(tokenizer, prompt_msgs)
    # ensure prompt ends ready for assistant — chat template already includes assistant
    full = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    prompt = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    input_ids = full["input_ids"].to(device)
    attn = full["attention_mask"].to(device)
    prompt_len = int(prompt["input_ids"].shape[1])
    # clamp if truncated oddly
    prompt_len = min(prompt_len, int(input_ids.shape[1]) - 1)

    out = model(input_ids=input_ids, attention_mask=attn)
    logits = out.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    logp = torch.log_softmax(logits, dim=-1)
    token_lp = logp.gather(2, labels.unsqueeze(-1)).squeeze(-1)
    # assistant region: positions >= prompt_len-1 in labels space
    start = max(prompt_len - 1, 0)
    resp_lp = token_lp[:, start:]
    # mask pad
    resp_mask = attn[:, 1:][:, start:]
    return (resp_lp * resp_mask).sum() / resp_mask.sum().clamp_min(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "bc_main_spawn_dpo.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    data_path = ROOT / cfg["data_path"]
    if not data_path.exists():
        raise SystemExit(f"Missing preference data: {data_path}")

    model_path = cfg.get("model_path") or cfg.get("model_name_or_path")
    if not model_path or not Path(str(model_path)).exists():
        model_path = cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B")
    device = cfg.get("device", "cuda:0")
    max_length = int(cfg.get("max_length", 2048))
    beta = float(cfg.get("beta", 0.1))
    lr = float(cfg.get("learning_rate", 5e-6))
    epochs = int(cfg.get("epochs", 1))
    grad_accum = int(cfg.get("grad_accum", 4))

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True
    )
    adapter = ROOT / cfg.get("init_adapter", "checkpoints/bc_main")
    load_path = adapter / "main" if (adapter / "main" / "adapter_config.json").exists() else adapter
    if (load_path / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, str(load_path), is_trainable=True)
        print(f"[dpo] loaded adapter {load_path}")
    else:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(cfg.get("lora_rank", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
            lora_dropout=0.0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(base, lora)
        print("[dpo] fresh LoRA")
    model.to(device)
    if bool(cfg.get("gradient_checkpointing", True)):
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        elif hasattr(getattr(model, "base_model", None), "gradient_checkpointing_enable"):
            model.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    model.train()

    # Free fragmented cache from prior failed runs
    torch.cuda.empty_cache()

    ds = PrefDataset(data_path, tok, max_length=max_length)
    if len(ds) == 0:
        raise SystemExit("empty preference dataset")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    out_dir = ROOT / cfg.get("output_dir", "checkpoints/bc_main_spawn_dpo")
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    running = 0.0
    opt.zero_grad(set_to_none=True)
    order = list(range(len(ds)))

    for ep in range(epochs):
        import random

        random.shuffle(order)
        for idx in order:
            item = ds[idx]
            chosen = item["chosen"]
            rejected = item["rejected"]

            lp_c = _token_logprob_sum(model, tok, chosen, max_length, device)
            lp_r = _token_logprob_sum(model, tok, rejected, max_length, device)
            loss = -torch.nn.functional.logsigmoid(beta * (lp_c - lp_r))
            loss_val = float(loss.detach())
            lp_c_val = float(lp_c.detach())
            lp_r_val = float(lp_r.detach())
            (loss / grad_accum).backward()
            del lp_c, lp_r, loss
            torch.cuda.empty_cache()
            running += loss_val
            step += 1
            if step % grad_accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                if (step // grad_accum) % 10 == 0:
                    print(
                        f"[dpo] ep={ep} step={step} loss={running/10:.4f} "
                        f"lp_c={lp_c_val:.2f} lp_r={lp_r_val:.2f}",
                        flush=True,
                    )
                    running = 0.0

        if step % grad_accum != 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

    save_dir = out_dir / "main"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(out_dir))
    meta = {"epochs": epochs, "steps": step, "beta": beta, "data": str(data_path), "n": len(ds)}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[dpo] saved → {save_dir}")
    print("MAIN_SPAWN_DPO_OK")


if __name__ == "__main__":
    main()
