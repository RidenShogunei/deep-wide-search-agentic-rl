#!/usr/bin/env bash
# Download Qwen3-32B (ModelScope preferred; HF fallback) and re-judge holdout JSONL.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
# Prefer dedicated judge env (vLLM); do not pollute Multi_ScienceWorld.
CONDA_ENV="${CONDA_ENV:-qwen32b_judge}"
conda activate "$CONDA_ENV"

INPUT="${INPUT:-outputs/eval_golddoc_holdout.jsonl}"
TP="${TP:-4}"
GPUS="${GPUS:-0,1,2,3}"
LIMIT="${LIMIT:-0}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
MS_CACHE="${MS_CACHE:-/home/jinxu/models/modelscope}"
PATH_FILE="outputs/qwen3_32b_path.txt"

unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE || true
mkdir -p outputs "$MS_CACHE"

resolve_model() {
  if [[ -f "$PATH_FILE" ]]; then
    local p
    p=$(cat "$PATH_FILE")
    if [[ -n "$p" && -f "$p/config.json" ]]; then
      echo "$p"
      return
    fi
  fi
  local cand
  cand=$(find "$MS_CACHE" \( -path "*/Qwen3-32B/config.json" -o -path "*/Qwen--Qwen3-32B/*/config.json" \) 2>/dev/null | head -1 || true)
  if [[ -n "$cand" ]]; then
    dirname "$cand"
    return
  fi
  if [[ -d "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-32B" ]]; then
    echo "$MODEL_ID"
    return
  fi
  echo ""
}

MODEL=$(resolve_model)
if [[ -z "$MODEL" ]]; then
  echo "[rejudge] model not found; downloading via ModelScope → $MS_CACHE"
  python -u - <<PY
from modelscope import snapshot_download
path = snapshot_download("$MODEL_ID", cache_dir="$MS_CACHE")
print(path)
open("$PATH_FILE", "w").write(path)
PY
  MODEL=$(cat "$PATH_FILE")
fi

echo "[rejudge] model=$MODEL"
OUT="${OUT:-${INPUT%.jsonl}_qwen32b_judge.jsonl}"
export CUDA_VISIBLE_DEVICES="$GPUS"
# Avoid flashinfer JIT (needs system nvcc / CUDA toolkit).
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLREDUCE_USE_FLASHINFER=0

CMD=(python -u scripts/rejudge_holdout_qwen32b.py
  --input "$INPUT"
  --out "$OUT"
  --model "$MODEL"
  --tensor-parallel-size "$TP"
  --resume
)
if [[ "$LIMIT" != "0" ]]; then
  CMD+=(--limit "$LIMIT")
fi

"${CMD[@]}" 2>&1 | tee "${OUT%.jsonl}.log"
echo "REJUDGE_PIPELINE_DONE out=$OUT"
