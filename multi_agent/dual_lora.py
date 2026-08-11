"""Shared Qwen base with independent Main/Sub LoRA adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

Role = Literal["main", "sub"]


DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class DualLoRAModel:
    """One base LM + two PEFT adapters (`main`, `sub`) with independent checkpoints."""

    def __init__(
        self,
        model_path: str,
        device: str | torch.device = "cuda",
        bf16: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
    ):
        self.model_path = model_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (bf16 and self.device.type == "cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

        main_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=DEFAULT_TARGET_MODULES,
        )
        # First adapter named "main"
        self.model: PeftModel = get_peft_model(base, main_cfg, adapter_name="main")
        sub_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=DEFAULT_TARGET_MODULES,
        )
        self.model.add_adapter("sub", sub_cfg)
        self.model.to(self.device)
        self.model.eval()
        self.active_role: Role = "main"
        self.set_adapter("main")

    def set_adapter(self, role: Role) -> None:
        if role not in {"main", "sub"}:
            raise ValueError(role)
        self.model.set_adapter(role)
        self.active_role = role

    def load_adapter(self, role: Role, path: str | Path) -> None:
        """Load a BC/PEFT adapter checkpoint into the named role (veRL-worker ready)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        # peft may save under path/<adapter_name>/ when adapter_name was set at train time
        candidates = [path, path / role, path / "main", path / "sub"]
        load_path = None
        for c in candidates:
            if (c / "adapter_config.json").exists():
                load_path = c
                break
        if load_path is None:
            raise FileNotFoundError(f"No adapter_config.json under {path}")
        self.model.load_adapter(str(load_path), adapter_name=role, is_trainable=False)
        self.set_adapter(role)

    def save_adapter(self, role: Role, path: str | Path, extra_meta: Optional[dict] = None) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.set_adapter(role)
        # Save into path/<role> for a stable layout, and also flatten copy tip in meta
        role_dir = path / role
        role_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, selected_adapters=[role])
        self.tokenizer.save_pretrained(path)
        meta = {
            "role": role,
            "base_model": self.model_path,
            "framework": "peft",
            "adapter_subdir": role,
            "loadable_by": "multi_agent.dual_lora.DualLoRAModel.load_adapter",
        }
        if extra_meta:
            meta.update(extra_meta)
        (path / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    @torch.no_grad()
    def generate(
        self,
        role: Role,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        self.set_adapter(role)
        tmpl_kw: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
        }
        try:
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": "x"}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            tmpl_kw["enable_thinking"] = False
        except TypeError:
            pass
        prompt = self.tokenizer.apply_chat_template(messages, **tmpl_kw)
        if hasattr(prompt, "input_ids"):
            input_ids = prompt.input_ids.to(self.device)
        else:
            input_ids = prompt.to(self.device)
        attention_mask = torch.ones_like(input_ids)
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=0.95,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        new_ids = out[0, input_ids.shape[-1] :].tolist()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": text,
            "token_ids": new_ids,
            "prompt_ids": input_ids[0].tolist(),
            "role": role,
        }

    def trainable_parameters(self, role: Role) -> list[torch.nn.Parameter]:
        self.set_adapter(role)
        return [p for n, p in self.model.named_parameters() if p.requires_grad and role in n]
