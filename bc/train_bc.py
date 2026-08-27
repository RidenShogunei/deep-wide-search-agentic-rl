#!/usr/bin/env python3
"""LoRA SFT for Main/Sub BC (HF + PEFT + Accelerate). Not veRL.

Single GPU:
  CUDA_VISIBLE_DEVICES=1 python bc/train_bc.py --config configs/bc_sub.yaml

Multi GPU (example: 4 cards):
  CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --mixed_precision bf16 \\
    bc/train_bc.py --config configs/bc_sub.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _chat_template_kwargs(tokenizer) -> dict[str, Any]:
    """Keep train/serve aligned for Qwen3.5 (disable thinking)."""
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {"enable_thinking": False}
    except TypeError:
        return {}


def _assistant_blocks_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert dsh content-block messages into OpenAI-style chat + tool_calls.

    Falls back to JSON-serialized blocks when a message cannot be flattened.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            out.append({"role": "system", "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)})
            continue
        if role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
            elif isinstance(content, list):
                texts = [
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                out.append({"role": "user", "content": "".join(texts) or json.dumps(content, ensure_ascii=False)})
            else:
                out.append({"role": "user", "content": str(content or "")})
            continue
        if role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(m.get("tool_call_id") or ""),
                    "name": str(m.get("name") or ""),
                    "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                }
            )
            continue
        if role == "assistant":
            if isinstance(content, str):
                out.append({"role": "assistant", "content": content})
                continue
            if not isinstance(content, list):
                out.append({"role": "assistant", "content": str(content or "")})
                continue
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    texts.append(str(b.get("text") or ""))
                elif b.get("type") == "tool-call":
                    args = b.get("arguments")
                    if not isinstance(args, str):
                        args = json.dumps(args or {}, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": str(b.get("id") or f"call_{len(tool_calls)}"),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name") or ""),
                                "arguments": args,
                            },
                        }
                    )
            row: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(texts) if texts else "",
            }
            if tool_calls:
                row["tool_calls"] = tool_calls
            # If empty content and no tool_calls, keep JSON blocks as last resort.
            if not row["content"] and not tool_calls:
                row["content"] = json.dumps(content, ensure_ascii=False)
            out.append(row)
            continue
        # Unknown role: stringify
        out.append({"role": str(role or "user"), "content": str(content or "")})
    return out


def _messages_have_dsh_blocks(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            return True
        if m.get("role") == "tool":
            return True
        if m.get("tool_calls"):
            return True
    return False


def _prepare_messages_for_chat(
    tokenizer, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Normalize dsh structured messages for ``apply_chat_template``."""
    if not _messages_have_dsh_blocks(messages):
        return messages
    openai_msgs = _assistant_blocks_to_openai(messages)
    # Probe whether this tokenizer accepts tool_calls / tool roles.
    try:
        _apply_chat(tokenizer, openai_msgs, add_generation_prompt=False)
        return openai_msgs
    except Exception:
        pass
    # Fallback: stable JSON serialization of each message (preserves tool-call blocks).
    flat: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role") or "user"
        content = m.get("content")
        if isinstance(content, list):
            content = json.dumps(content, ensure_ascii=False)
        elif role == "tool":
            content = json.dumps(
                {
                    "tool_call_id": m.get("tool_call_id"),
                    "name": m.get("name"),
                    "content": content,
                },
                ensure_ascii=False,
            )
            role = "user"
        flat.append({"role": "assistant" if role == "assistant" else ("system" if role == "system" else "user"), "content": str(content or "")})
    return flat


def _apply_chat(tokenizer, messages: list[dict[str, Any]], **extra) -> str:
    kw = _chat_template_kwargs(tokenizer)
    kw.update(extra)
    return tokenizer.apply_chat_template(messages, tokenize=False, **kw)


def _reinforce_answer_system(row: dict[str, Any]) -> dict[str, Any]:
    """Nudge Main system prompt: prefer ANSWER once reports exist."""
    msgs = list(row.get("messages") or [])
    if not msgs or msgs[0].get("role") != "system":
        return row
    extra = (
        " If reports is non-empty and evidence is sufficient to answer the question, "
        'you MUST output {"action":"ANSWER","answer":"..."} instead of spawning more jobs.'
    )
    sys_c = msgs[0].get("content") or ""
    if "MUST output" in sys_c:
        return row
    msgs[0] = {**msgs[0], "content": sys_c + extra}
    return {**row, "messages": msgs}


def _expand_assistant_turns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One supervised example per assistant turn (strengthens tool_call learning)."""
    out: list[dict[str, Any]] = []
    for r in rows:
        msgs = r.get("messages") or []
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            # Skip empty assistant placeholders
            content = m.get("content")
            if content in (None, "", []):
                if not m.get("tool_calls"):
                    continue
            out.append(
                {
                    **{k: v for k, v in r.items() if k != "messages"},
                    "messages": msgs[: i + 1],
                    "tag": f"{r.get('tag', 'demo')}_asst{i}",
                }
            )
    return out


def _oversample_by_tag(
    rows: list[dict[str, Any]], rules: dict[str, int]
) -> list[dict[str, Any]]:
    """Repeat rows whose tag equals or starts with a rule key. e.g. {'answer': 3}."""
    if not rules:
        return rows
    out: list[dict[str, Any]] = []
    for r in rows:
        tag = str(r.get("tag") or "")
        mult = 1
        for key, m in rules.items():
            if tag == key or tag.startswith(str(key)):
                mult = max(1, int(m))
                break
        for _ in range(mult):
            out.append(r)
    return out


class ChatSFTDataset(Dataset):
    def __init__(
        self,
        path: Path,
        tokenizer,
        max_length: int = 1536,
        *,
        assistant_only: bool = True,
        expand_turns: bool = True,
        oversample_tags: dict[str, int] | None = None,
        reinforce_main_answer_prompt: bool = False,
    ):
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if reinforce_main_answer_prompt:
            rows = [_reinforce_answer_system(r) for r in rows]
        rows = _oversample_by_tag(rows, oversample_tags or {})
        if expand_turns:
            rows = _expand_assistant_turns(rows)
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.assistant_only = assistant_only
        # Keep the end (assistant target), drop long prefixes if needed.
        self.tokenizer.truncation_side = "left"

    def __len__(self):
        return len(self.rows)

    def _mask_assistant_labels(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tok = self.tokenizer
        messages = _prepare_messages_for_chat(tok, messages)
        # Expanded (or any) example ending in assistant: train exactly like inference.
        # prompt = chat_template(..., add_generation_prompt=True, enable_thinking=False)
        #      → ends with <think>\n\n</think>\n\n
        # target = last assistant content (+ im_end if template uses it)
        if (
            self.assistant_only
            and messages
            and messages[-1].get("role") == "assistant"
        ):
            prompt = _apply_chat(tok, messages[:-1], add_generation_prompt=True)
            # Match completed-turn ending used by Qwen chat template.
            response = messages[-1].get("content")
            if not isinstance(response, str):
                response = json.dumps(response, ensure_ascii=False)
            # Prefer template-consistent closing if present in a full render.
            full_ref = _apply_chat(tok, messages, add_generation_prompt=False)
            if full_ref.startswith(prompt):
                target = full_ref[len(prompt) :]
            else:
                # Fallback when historical assistant render omits empty-think preamble:
                # still supervise the raw assistant text after the inference prompt.
                target = response
                if not target.endswith("<|im_end|>"):
                    target = target + "<|im_end|>"

            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tok(target, add_special_tokens=False)["input_ids"]
            full_ids = prompt_ids + target_ids
            if len(full_ids) > self.max_length:
                full_ids = full_ids[-self.max_length :]
            labels = list(full_ids)
            # Mask prompt tokens that survived left truncation.
            n_prompt_kept = max(0, len(full_ids) - len(target_ids))
            for j in range(n_prompt_kept):
                labels[j] = -100
            # If truncation ate the whole target, keep last quarter supervised.
            if all(x == -100 for x in labels) and full_ids:
                cut = max(1, len(full_ids) // 4)
                for j in range(len(full_ids) - cut, len(full_ids)):
                    labels[j] = full_ids[j]
            return {
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

        # Multi-turn packed fallback (expand_turns=False)
        full_text = _apply_chat(tok, messages, add_generation_prompt=False)
        full_ids = tok(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]
        labels = list(full_ids) if not self.assistant_only else [-100] * len(full_ids)
        if self.assistant_only and full_ids:
            cut = max(1, len(full_ids) // 4)
            for j in range(len(full_ids) - cut, len(full_ids)):
                labels[j] = full_ids[j]
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, idx):
        messages = self.rows[idx]["messages"]
        return self._mask_assistant_labels(messages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    from accelerate import Accelerator
    from accelerate.utils import set_seed

    mixed = "bf16" if cfg.get("bf16", True) else "no"
    accelerator = Accelerator(mixed_precision=mixed)
    set_seed(int(cfg.get("seed", 0)))
    is_main = accelerator.is_main_process

    role = cfg["role"]
    assert role in {"main", "sub"}
    data_path = ROOT / cfg["data_path"]
    out_dir = ROOT / cfg["output_dir"]
    model_path = cfg.get("model_path")
    if not model_path or not Path(model_path).exists():
        model_path = cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B")

    assistant_only = bool(cfg.get("assistant_only", True))
    expand_turns = bool(cfg.get("expand_assistant_turns", True))
    oversample_tags = cfg.get("oversample_tags") or {}
    if not isinstance(oversample_tags, dict):
        oversample_tags = {}
    reinforce_answer = bool(cfg.get("reinforce_main_answer_prompt", False))

    if is_main:
        print(
            f"[bc] role={role} model={model_path} "
            f"world_size={accelerator.num_processes} "
            f"mixed={mixed} assistant_only={assistant_only} "
            f"expand_turns={expand_turns} oversample={oversample_tags} "
            f"reinforce_answer={reinforce_answer}"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
        if hasattr(base, "config"):
            base.config.use_cache = False

    init_adapter = cfg.get("init_adapter") or cfg.get("hotstart_adapter")
    init_path: Path | None = None
    if init_adapter:
        cand = ROOT / str(init_adapter)
        if (cand / role / "adapter_config.json").exists():
            init_path = cand / role
        elif (cand / "adapter_config.json").exists():
            init_path = cand
        else:
            raise SystemExit(f"init_adapter not found under {cand}")

    if init_path is not None:
        from peft import PeftModel

        if is_main:
            print(f"[bc] hotstart adapter from {init_path}")
        model = PeftModel.from_pretrained(
            base,
            str(init_path),
            adapter_name=role,
            is_trainable=True,
        )
    else:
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
    if is_main:
        model.print_trainable_parameters()

    ds = ChatSFTDataset(
        data_path,
        tokenizer,
        max_length=int(cfg.get("max_length", 1536)),
        assistant_only=assistant_only,
        expand_turns=expand_turns,
        oversample_tags={str(k): int(v) for k, v in oversample_tags.items()},
        reinforce_main_answer_prompt=reinforce_answer,
    )
    if is_main:
        print(f"[bc] examples={len(ds)} (after expand={expand_turns})")
    n = min(len(ds), int(cfg.get("max_samples", len(ds))))
    pad_id = tokenizer.pad_token_id or 0

    def _collate(features):
        input_ids = pad_sequence(
            [f["input_ids"] for f in features],
            batch_first=True,
            padding_value=pad_id,
        )
        attention_mask = pad_sequence(
            [f["attention_mask"] for f in features],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [f["labels"] for f in features],
            batch_first=True,
            padding_value=-100,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    loader = DataLoader(
        Subset(ds, list(range(n))),
        batch_size=int(cfg.get("batch_size", 1)),
        shuffle=True,
        collate_fn=_collate,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.get("learning_rate", 1e-4)),
    )

    model, opt, loader = accelerator.prepare(model, opt, loader)

    max_steps = int(cfg.get("max_steps", 50))
    step = 0
    losses: list[float] = []
    model.train()
    while step < max_steps:
        for batch in loader:
            if step >= max_steps:
                break
            with accelerator.accumulate(model):
                out = model(**batch)
                loss = out.loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            loss_val = float(accelerator.gather(loss.detach()).mean().cpu())
            losses.append(loss_val)
            step += 1
            if is_main and (step % 10 == 0 or step == 1):
                print(f"[{role}] step={step} loss={loss_val:.4f}")

    accelerator.wait_for_everyone()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Avoid accelerate.unwrap_model → deepspeed import (needs CUDA_HOME).
        unwrapped = model
        while hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
        unwrapped.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        meta = {
            "role": role,
            "base_model": model_path,
            "steps": step,
            "mean_loss": sum(losses) / max(1, len(losses)),
            "data_path": str(data_path),
            "init_adapter": str(init_path) if init_path is not None else None,
            "num_processes": accelerator.num_processes,
            "max_length": int(cfg.get("max_length", 1536)),
            "assistant_only": assistant_only,
            "expand_assistant_turns": expand_turns,
            "oversample_tags": oversample_tags,
            "reinforce_main_answer_prompt": reinforce_answer,
            "enable_thinking": False,
            "truncation_side": "left",
            "framework": "transformers+peft+accelerate",
            "loadable_by": "multi_agent.dual_lora.DualLoRAModel.load_adapter",
        }
        (out_dir / "adapter_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"[{role}] saved {out_dir} mean_loss={meta['mean_loss']:.4f}")
        print("BC_TRAIN_OK")


if __name__ == "__main__":
    # Allow bare `python bc/train_bc.py` (1 process) or accelerate launch (N processes)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
