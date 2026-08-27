#!/usr/bin/env bash
# Train Sub + Main LoRA SFT in parallel on two GPUs (default: 0=Sub, 1=Main).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

SUB_GPU="${SUB_GPU:-0}"
MAIN_GPU="${MAIN_GPU:-1}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mkdir -p logs checkpoints

echo "[sft] Sub on GPU ${SUB_GPU} → checkpoints/bc_sub_native_ma_v14"
CUDA_VISIBLE_DEVICES="${SUB_GPU}" nohup python -u bc/train_bc.py \
  --config configs/bc_sub_native_ma_v14.yaml \
  > logs/bc_sub_native_ma_v14.log 2>&1 &
SUB_PID=$!
echo "${SUB_PID}" > logs/bc_sub_native_ma_v14.pid

echo "[sft] Main on GPU ${MAIN_GPU} → checkpoints/bc_main_native_ma_v14"
CUDA_VISIBLE_DEVICES="${MAIN_GPU}" nohup python -u bc/train_bc.py \
  --config configs/bc_main_native_ma_v14.yaml \
  > logs/bc_main_native_ma_v14.log 2>&1 &
MAIN_PID=$!
echo "${MAIN_PID}" > logs/bc_main_native_ma_v14.pid

echo "SUB_PID=${SUB_PID} MAIN_PID=${MAIN_PID}"
sleep 8
tail -5 logs/bc_sub_native_ma_v14.log || true
tail -5 logs/bc_main_native_ma_v14.log || true
