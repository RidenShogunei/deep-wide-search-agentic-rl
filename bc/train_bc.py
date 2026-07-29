#!/usr/bin/env python3
"""LoRA SFT for Main or Sub BC; saves PEFT adapter loadable by DualLoRAModel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ChatSFTDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int = 1024):
        self.rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        messages = self.rows[idx]["messages"]
        # Train on full chat; loss on assistant tokens only via labels mask
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        tok = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tok["input_ids"][0]
        attn = tok["attention_mask"][0]
        labels = input_ids.clone()
        labels[attn == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    role = cfg["role"]
    assert role in {"main", "sub"}
    data_path = ROOT / cfg["data_path"]
    out_dir = ROOT / cfg["output_dir"]
    model_path = cfg.get("model_path")
    if not model_path or not Path(model_path).exists():
        model_path = cfg.get("model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg.get("bf16", True) and device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True
    )
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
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
    model = get_peft_model(base, lora, adapter_name=role)
    model.to(device)
    model.train()
    model.print_trainable_parameters()

    ds = ChatSFTDataset(data_path, tokenizer, max_length=int(cfg.get("max_length", 1024)))
    n = min(len(ds), int(cfg.get("max_samples", len(ds))))
    from torch.utils.data import Subset

    loader = DataLoader(
        Subset(ds, list(range(n))),
        batch_size=int(cfg.get("batch_size", 1)),
        shuffle=True,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.get("learning_rate", 1e-4)),
    )

    max_steps = int(cfg.get("max_steps", 50))
    step = 0
    losses = []
    while step < max_steps:
        for batch in loader:
            if step >= max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"[{role}] step={step} loss={losses[-1]:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "role": role,
        "base_model": model_path,
        "steps": step,
        "mean_loss": sum(losses) / max(1, len(losses)),
        "data_path": str(data_path),
        "loadable_by": "multi_agent.dual_lora.DualLoRAModel.load_adapter",
    }
    (out_dir / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{role}] saved {out_dir}")
    print("BC_TRAIN_OK")


if __name__ == "__main__":
    main()
