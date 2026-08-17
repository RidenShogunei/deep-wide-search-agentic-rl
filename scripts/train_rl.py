#!/usr/bin/env python3
"""Phase-3 unified RL entry: single | shared | independent | alternating.

Example:
  CUDA_VISIBLE_DEVICES=1 python scripts/train_rl.py --config configs/exp_alternating.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "exp_alternating.yaml",
    )
    ap.add_argument(
        "--exp",
        choices=[
            "single",
            "shared",
            "independent",
            "alternating",
            "sub_only",
            "main_only",
        ],
        default=None,
        help="Override exp mode from config",
    )
    args = ap.parse_args()

    os.chdir(ROOT)
    with args.config.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = OmegaConf.create(raw)
    if args.exp:
        cfg.exp = args.exp

    from envs.browsecomp_plus.dataset import load_decrypted_jsonl
    from rl.alternating_trainer import AlternatingTrainer

    dec = Path(cfg.decrypted_jsonl)
    if not dec.exists():
        raise SystemExit(f"Missing {dec}. Run: bash scripts/setup_data.sh")
    if not Path(cfg.index_path).exists():
        raise SystemExit(f"Missing BM25 index at {cfg.index_path}")

    all_tasks = load_decrypted_jsonl(dec)
    # Prefer custom train split (holdout never used for RL updates).
    if bool(cfg.get("use_train_split", False)):
        from bc.splits import load_or_create_split

        split_path = Path(cfg.get("split_ids", "data/bc/split_ids.json"))
        split = load_or_create_split(dec, split_path)
        train_ids = set(split["train_ids"])
        holdout_ids = set(split["holdout_ids"])
        train_tasks = [t for t in all_tasks if str(t.get("query_id")) in train_ids]
        eval_tasks = [t for t in all_tasks if str(t.get("query_id")) in holdout_ids]
        # stable order
        train_tasks.sort(key=lambda t: str(t.get("query_id")))
        eval_tasks.sort(key=lambda t: str(t.get("query_id")))
        n_eval = int(cfg.get("eval_n", 4))
        tasks = train_tasks  # trainer samples train tasks; eval uses holdout
        # Keep full holdout pool for fixed-report eval; avoid OmegaConf resolving
        # "${...}" inside gold doc strings by storing a plain list attribute later.
        cfg.eval_tasks = []
        print(
            f"[train_rl] exp={cfg.exp} train_tasks={len(train_tasks)} "
            f"holdout_pool={len(eval_tasks)} eval_n={n_eval} config={args.config}"
        )
    else:
        n_need = max(int(cfg.get("tasks_per_step", 2)), int(cfg.get("eval_n", 4)))
        tasks = all_tasks[: max(n_need, 8)]
        eval_tasks = tasks
        print(f"[train_rl] exp={cfg.exp} tasks={len(tasks)} config={args.config}")

    trainer = AlternatingTrainer(cfg)
    # Plain Python list (not OmegaConf) so gold texts with "${" stay literal.
    trainer.eval_task_pool = list(eval_tasks) if bool(cfg.get("use_train_split", False)) else list(tasks)
    summary = trainer.fit(tasks)

    mode = str(cfg.exp).lower()
    if mode == "alternating":
        main_ckpt = Path(cfg.get("main_ckpt_dir", "checkpoints/rl_main"))
        sub_ckpt = Path(cfg.get("sub_ckpt_dir", "checkpoints/rl_sub"))
        if not (main_ckpt.exists() and sub_ckpt.exists()):
            raise SystemExit("Acceptance failure: missing rl_main / rl_sub checkpoints")
        eval_glob = list(Path(cfg.get("outputs_dir", "outputs")).glob("eval_alternating_*.json"))
        if not eval_glob:
            raise SystemExit("Acceptance failure: missing eval JSON")
        print(f"[train_rl] main_ckpt={main_ckpt} sub_ckpt={sub_ckpt}")
        print(f"[train_rl] eval={eval_glob[0]}")
        print("ALTERNATING_RL_OK")
    else:
        print(f"TRAIN_RL_OK mode={mode}")

    print("[train_rl] done:", summary.get("elapsed_s"), "s")


if __name__ == "__main__":
    main()
