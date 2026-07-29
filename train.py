#!/usr/bin/env python3
"""Phase-1 entry: BrowseComp-Plus + single-agent LoRA GRPO (veRL core_algos).

  python train.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent_loop.browsecomp_plus_loop import LocalToolAgentRunner
from envs.browsecomp_plus.dataset import ensure_smoke_dataset, load_decrypted_jsonl
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from rl.grpo_verl import grpo_update


def _resolve_model_path(cfg) -> str:
    local = cfg.smoke.get("model_path")
    if local and Path(str(local)).exists():
        return str(local)
    return str(cfg.smoke.get("model_name_or_path", "Qwen/Qwen3.5-9B"))


def _load_config(path: Path):
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return OmegaConf.create(raw)


def build_generate_fn(
    model, tokenizer, device, max_new_tokens: int = 256, temperature: float = 0.7
):
    @torch.no_grad()
    def generate_fn(messages, tools_schema):
        sys_parts = []
        if tools_schema:
            sys_parts.append(
                "You can call tools using:\n"
                '<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>\n'
                'or <tool_call>{"name":"get_document","arguments":{"docid":"..."}}</tool_call>\n'
                "When ready, answer with Exact Answer: ..."
            )
        chat = []
        if sys_parts:
            chat.append({"role": "system", "content": "\n".join(sys_parts)})
        for m in messages:
            role = m.get("role", "user")
            if role == "tool":
                chat.append(
                    {
                        "role": "user",
                        "content": f"[tool:{m.get('name','tool')}] {m.get('content','')[:3000]}",
                    }
                )
            else:
                chat.append(
                    {
                        "role": role
                        if role in {"system", "user", "assistant"}
                        else "user",
                        "content": m.get("content", ""),
                    }
                )

        prompt = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if hasattr(prompt, "input_ids"):
            prompt_ids = prompt.input_ids.to(device)
        else:
            prompt_ids = prompt.to(device)
        out = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        new_ids = out[0, prompt_ids.shape[-1] :].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": text,
            "token_ids": new_ids,
            "prompt_ids": prompt_ids[0].tolist(),
            "tokenize_fn": lambda s: tokenizer.encode(s, add_special_tokens=False)[:256],
        }

    return generate_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "train_grpo_qwen_lora.yaml"
    )
    args = ap.parse_args()

    cfg = _load_config(args.config)
    os.chdir(ROOT)

    dec = Path(cfg.browsecomp_plus.decrypted_jsonl)
    train_pq = Path(cfg.browsecomp_plus.train_parquet)
    if not dec.exists() or not train_pq.exists():
        print("[train] Preparing smoke dataset...")
        if not dec.exists():
            raise SystemExit(f"Missing {dec}. Run: bash scripts/setup_data.sh")
        ensure_smoke_dataset(
            decrypted_jsonl=dec,
            train_parquet=train_pq,
            val_parquet=Path(cfg.browsecomp_plus.val_parquet),
            n_train=16,
            n_val=4,
            seed=int(cfg.smoke.seed),
        )

    tasks = load_decrypted_jsonl(dec)[: int(cfg.smoke.max_episodes)]
    print(f"[train] Loaded {len(tasks)} BrowseComp-Plus tasks")

    index_path = Path(cfg.browsecomp_plus.index_path)
    bc_root = Path(cfg.browsecomp_plus.browsecomp_plus_root)
    if not index_path.exists():
        raise SystemExit(f"Missing BM25 index at {index_path}. Run: bash scripts/setup_data.sh")
    if not bc_root.exists():
        raise SystemExit(f"Missing BrowseComp-Plus at {bc_root}")

    tools = BrowseCompPlusTools.from_bm25(
        index_path=index_path,
        browsecomp_plus_root=bc_root,
        k=int(cfg.browsecomp_plus.top_k),
    )
    print("[train] BM25 searcher ready")

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = _resolve_model_path(cfg)
    print(f"[train] Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device(cfg.smoke.device if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (cfg.smoke.bf16 and device.type == "cuda")
        else torch.float32
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.smoke.lora_rank),
        lora_alpha=int(cfg.smoke.lora_alpha),
        lora_dropout=float(cfg.smoke.lora_dropout),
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
    model = get_peft_model(base, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.smoke.learning_rate),
    )

    generate_fn = build_generate_fn(
        model,
        tokenizer,
        device,
        max_new_tokens=int(cfg.smoke.max_new_tokens),
        temperature=0.7,
    )
    runner = LocalToolAgentRunner(
        tools=tools,
        generate_fn=generate_fn,
        evaluator=BrowseCompPlusEvaluator(mode=str(cfg.browsecomp_plus.evaluator_mode)),
        max_turns=int(cfg.browsecomp_plus.max_turns),
        trajectory_dir=str(cfg.browsecomp_plus.trajectory_dir),
    )

    group_size = int(cfg.smoke.group_size)
    episodes: list[dict[str, Any]] = []
    t0 = time.time()
    for gi, task in enumerate(tasks):
        for k in range(group_size):
            print(f"[train] rollout task={task['query_id']} group={gi} sample={k}")
            model.eval()
            ep = runner.run_episode(task)
            ep["group_id"] = gi
            ep["query_id"] = task["query_id"]
            episodes.append(ep)
            n_search = sum(1 for c in ep["tool_calls"] if c["name"] == "search")
            print(
                f"  reward={ep['reward']} turns={ep['num_turns']} "
                f"n_search={n_search} traj={ep['trajectory_path']}"
            )
            if n_search < 1:
                raise RuntimeError(
                    "Acceptance failure: search tool was not called during rollout"
                )

    print(f"[train] Rollout done in {time.time()-t0:.1f}s; episodes={len(episodes)}")
    print("[train] Running veRL GRPO update...")
    metrics = grpo_update(model, tokenizer, optimizer, episodes, device)
    print("[train] GRPO metrics:", json.dumps(metrics, indent=2))

    ckpt_dir = Path(cfg.smoke.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    meta = {
        "metrics": metrics,
        "n_episodes": len(episodes),
        "model_path": model_path,
        "algo": "grpo",
        "framework": "verl.trainer.ppo.core_algos",
        "rewards": [e["reward"] for e in episodes],
        "episode_ids": [e["episode_id"] for e in episodes],
    }
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] Checkpoint saved to {ckpt_dir}")
    print("TRAIN_OK")


if __name__ == "__main__":
    main()
