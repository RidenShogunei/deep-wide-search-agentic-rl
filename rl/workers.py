"""Main/Sub workers and WorkerGroups for Phase-3 GRPO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_agent.dual_lora import DEFAULT_TARGET_MODULES, DualLoRAModel
from rl.grpo_verl import grpo_update

Role = Literal["main", "sub", "shared"]


class PolicyWorker:
    """Owns one LoRA adapter (or shared), AdamW, and policy_version."""

    def __init__(
        self,
        role: Role,
        model: PeftModel | DualLoRAModel,
        tokenizer,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        checkpoint_dir: str | Path,
        adapter_name: str | None = None,
    ):
        self.role = role
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.adapter_name = adapter_name or ("shared" if role == "shared" else role)
        self.policy_version = 0
        self._trainable = True

    def _peft(self) -> PeftModel:
        if isinstance(self.model, DualLoRAModel):
            return self.model.model
        return self.model

    def set_trainable(self, trainable: bool) -> None:
        self._trainable = trainable
        peft = self._peft()
        name = self.adapter_name
        for n, p in peft.named_parameters():
            if "lora" not in n.lower():
                continue
            # match adapter suffix in peft param names
            if name in n or (self.role == "shared" and "lora" in n.lower()):
                p.requires_grad = trainable

    def freeze(self) -> None:
        self.set_trainable(False)

    def unfreeze(self) -> None:
        self.set_trainable(True)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        peft = self._peft()
        if isinstance(self.model, DualLoRAModel):
            role = "main" if self.role == "shared" else self.role  # type: ignore[assignment]
            if self.role == "shared":
                # shared DualLoRA shouldn't happen; fall through
                peft.set_adapter("main")
            else:
                self.model.set_adapter(self.role)  # type: ignore[arg-type]
        else:
            try:
                peft.set_adapter(self.adapter_name)
            except (ValueError, KeyError):
                pass

        peft.eval()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if hasattr(prompt, "input_ids"):
            input_ids = prompt.input_ids.to(self.device)
        else:
            input_ids = prompt.to(self.device)
        with torch.no_grad():
            out = peft.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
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
            "role": self.role,
            "policy_version": self.policy_version,
        }

    def grpo_update(self, batch: list[dict[str, Any]]) -> dict[str, float]:
        if not batch:
            print(f"[worker:{self.role}] empty GRPO batch; skip update")
            return {"loss": 0.0, "mean_reward": 0.0, "n": 0.0, "skipped": 1.0}
        if not self._trainable:
            raise RuntimeError(f"Worker {self.role} is frozen; cannot GRPO update")
        peft = self._peft()
        if isinstance(self.model, DualLoRAModel):
            self.model.set_adapter(self.role)  # type: ignore[arg-type]
        else:
            try:
                peft.set_adapter(self.adapter_name)
            except (ValueError, KeyError):
                pass
        self.set_trainable(True)
        max_seq_len = int(getattr(self, "grpo_max_seq_len", 4096) or 4096)
        max_response_len = int(getattr(self, "grpo_max_response_len", 2048) or 2048)
        microbatch_size = int(getattr(self, "grpo_microbatch_size", 1) or 1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics = grpo_update(
            peft,
            self.tokenizer,
            self.optimizer,
            batch,
            self.device,
            max_seq_len=max_seq_len,
            max_response_len=max_response_len,
            microbatch_size=microbatch_size,
        )
        self.policy_version += 1
        metrics["policy_version"] = float(self.policy_version)
        return metrics

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.checkpoint_dir)
        path.mkdir(parents=True, exist_ok=True)
        peft = self._peft()
        if isinstance(self.model, DualLoRAModel):
            self.model.save_adapter(self.role, path, extra_meta={"policy_version": self.policy_version})  # type: ignore[arg-type]
        else:
            try:
                peft.set_adapter(self.adapter_name)
                peft.save_pretrained(path, selected_adapters=[self.adapter_name])
            except TypeError:
                peft.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
        meta = {
            "role": self.role,
            "adapter_name": self.adapter_name,
            "policy_version": self.policy_version,
            "framework": "peft+verl_grpo",
        }
        (path / "worker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    def load(self, path: str | Path) -> None:
        path = Path(path)
        if isinstance(self.model, DualLoRAModel):
            self.model.load_adapter(self.role, path)  # type: ignore[arg-type]
        else:
            # reload adapter weights into peft model
            from peft import set_peft_model_state_dict
            # Prefer load_adapter if available
            try:
                self._peft().load_adapter(str(path), adapter_name=self.adapter_name, is_trainable=True)
            except Exception:
                pass
        meta_path = path / "worker_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.policy_version = int(meta.get("policy_version", 0))


class WorkerGroup:
    """Thin manager (size=1 for smoke) holding one PolicyWorker."""

    def __init__(self, worker: PolicyWorker):
        self.workers = [worker]
        self.worker = worker

    @property
    def policy_version(self) -> int:
        return self.worker.policy_version

    def generate(self, messages, **kwargs):
        return self.worker.generate(messages, **kwargs)

    def set_trainable(self, trainable: bool) -> None:
        self.worker.set_trainable(trainable)

    def freeze(self) -> None:
        self.worker.freeze()

    def unfreeze(self) -> None:
        self.worker.unfreeze()

    def grpo_update(self, batch: list[dict[str, Any]]) -> dict[str, float]:
        return self.worker.grpo_update(batch)

    def save(self, path=None):
        return self.worker.save(path)

    def load(self, path):
        return self.worker.load(path)


MainWorker = PolicyWorker
SubWorker = PolicyWorker


def build_shared_model(
    model_path: str,
    device: str | torch.device = "cuda",
    bf16: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
) -> tuple[PeftModel, Any, torch.device]:
    device_t = torch.device(device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (bf16 and device_t.type == "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=DEFAULT_TARGET_MODULES,
    )
    model = get_peft_model(base, lora_cfg, adapter_name="shared")
    model.to(device_t)
    return model, tokenizer, device_t


def build_worker_groups(
    mode: str,
    model_path: str,
    device: str = "cuda",
    bf16: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    learning_rate: float = 1e-5,
    main_ckpt_dir: str = "checkpoints/rl_main",
    sub_ckpt_dir: str = "checkpoints/rl_sub",
    shared_ckpt_dir: str = "checkpoints/rl_shared",
    main_adapter: Optional[str] = None,
    sub_adapter: Optional[str] = None,
) -> tuple[WorkerGroup, WorkerGroup, Any]:
    """Return (main_group, sub_group, dual_or_shared_handle).

    For shared/single: both groups wrap the same underlying weights.
    For independent/alternating: DualLoRAModel with separate optimizers.
    """
    mode = mode.lower()
    if mode in {"shared", "single"}:
        model, tokenizer, device_t = build_shared_model(
            model_path, device=device, bf16=bf16, lora_rank=lora_rank, lora_alpha=lora_alpha
        )
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=learning_rate)
        ckpt = shared_ckpt_dir if mode == "shared" else main_ckpt_dir
        shared_w = PolicyWorker(
            role="shared",
            model=model,
            tokenizer=tokenizer,
            optimizer=opt,
            device=device_t,
            checkpoint_dir=ckpt,
            adapter_name="shared",
        )
        # Same worker referenced by both groups
        main_g = WorkerGroup(shared_w)
        sub_g = WorkerGroup(shared_w)
        return main_g, sub_g, model

    dual = DualLoRAModel(
        model_path=model_path,
        device=device,
        bf16=bf16,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
    )
    if main_adapter and Path(main_adapter).exists():
        try:
            dual.load_adapter("main", main_adapter)
        except Exception as e:
            print(f"[workers] skip main adapter load: {e}")
    if sub_adapter and Path(sub_adapter).exists():
        try:
            dual.load_adapter("sub", sub_adapter)
        except Exception as e:
            print(f"[workers] skip sub adapter load: {e}")

    # Enable grads per adapter
    for role in ("main", "sub"):
        dual.set_adapter(role)
        for n, p in dual.model.named_parameters():
            if "lora" in n.lower() and role in n:
                p.requires_grad = True

    main_params = [
        p for n, p in dual.model.named_parameters() if p.requires_grad and "main" in n
    ]
    sub_params = [
        p for n, p in dual.model.named_parameters() if p.requires_grad and "sub" in n
    ]
    # Fallback if naming differs
    if not main_params or not sub_params:
        all_lora = [p for n, p in dual.model.named_parameters() if "lora" in n.lower()]
        mid = max(1, len(all_lora) // 2)
        main_params = main_params or all_lora[:mid]
        sub_params = sub_params or all_lora[mid:]

    main_opt = torch.optim.AdamW(main_params, lr=learning_rate)
    sub_opt = torch.optim.AdamW(sub_params, lr=learning_rate)

    main_w = PolicyWorker(
        role="main",
        model=dual,
        tokenizer=dual.tokenizer,
        optimizer=main_opt,
        device=dual.device,
        checkpoint_dir=main_ckpt_dir,
        adapter_name="main",
    )
    sub_w = PolicyWorker(
        role="sub",
        model=dual,
        tokenizer=dual.tokenizer,
        optimizer=sub_opt,
        device=dual.device,
        checkpoint_dir=sub_ckpt_dir,
        adapter_name="sub",
    )
    return WorkerGroup(main_w), WorkerGroup(sub_w), dual
