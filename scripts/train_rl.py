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
        choices=["single", "shared", "independent", "alternating"],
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

    # Load enough tasks for train + eval smoke
    n_need = max(int(cfg.get("tasks_per_step", 2)), int(cfg.get("eval_n", 4)))
    tasks = load_decrypted_jsonl(dec)[: max(n_need, 8)]
    print(f"[train_rl] exp={cfg.exp} tasks={len(tasks)} config={args.config}")

    trainer = AlternatingTrainer(cfg)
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
