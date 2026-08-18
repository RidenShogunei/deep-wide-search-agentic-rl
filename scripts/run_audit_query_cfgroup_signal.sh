#!/usr/bin/env bash
# Counterfactual Query Process-GRPO — signal audit (no training).
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld

N_STATES="${N_STATES:-64}"
# Prefer CFGROUP_K so ambient GROUP_SIZE (e.g. from old DPO runs) cannot leak in.
GROUP_SIZE="${CFGROUP_K:-${GROUP_SIZE:-4}}"
LIMIT="${LIMIT:-0}"
GPU="${GPU:-0}"
DOWNSTREAM="${DOWNSTREAM:-1}"
RESUME="${RESUME:-}"
OUT="${OUT:-outputs/audit_query_cfgroup_signal.jsonl}"
SUMMARY="${SUMMARY:-outputs/audit_query_cfgroup_signal_summary.json}"
STATES_CACHE="${STATES_CACHE:-outputs/audit_query_cfgroup_states.json}"

EXTRA=(--states-cache "$STATES_CACHE")
if [[ "$DOWNSTREAM" == "1" ]]; then
  EXTRA+=(--with-downstream)
fi
if [[ -n "$LIMIT" && "$LIMIT" != "0" ]]; then
  EXTRA+=(--limit "$LIMIT")
fi
if [[ "$RESUME" == "1" ]]; then
  EXTRA+=(--resume)
fi

export CUDA_VISIBLE_DEVICES="$GPU"
echo "[audit] GPU=$GPU n_states=$N_STATES K=$GROUP_SIZE downstream=$DOWNSTREAM limit=$LIMIT"
python -u scripts/audit_query_cfgroup_signal.py \
  --config configs/audit_query_cfgroup_signal.yaml \
  --n-states "$N_STATES" \
  --group-size "$GROUP_SIZE" \
  --out "$OUT" \
  --summary "$SUMMARY" \
  "${EXTRA[@]}"
