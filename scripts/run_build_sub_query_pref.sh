#!/usr/bin/env bash
# Build Sub query preference data (snippet_contains_answer). Run after iface ablation gate.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p data/bc outputs

LIMIT="${LIMIT:-0}"
GROUP_SIZE="${GROUP_SIZE:-4}"
GPU="${GPU:-0}"

CUDA_VISIBLE_DEVICES=$GPU python -u scripts/build_sub_query_pref.py \
  --limit "$LIMIT" \
  --group-size "$GROUP_SIZE" \
  --require-snip-diff \
  --out data/bc/sub_query_pref.jsonl \
  --summary outputs/sub_query_pref_summary.json \
  2>&1 | tee outputs/build_sub_query_pref.log

echo "BUILD_SUB_QUERY_PREF_DONE"
