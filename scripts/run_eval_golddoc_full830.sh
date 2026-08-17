#!/usr/bin/env bash
# Full 830-question eval: bc_main + bc_sub_golddoc, snip512, 7-GPU shards.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-dummy}"

NSHARD="${NSHARD:-7}"
GPUS="${GPUS:-0,1,2,3,4,5,6}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
TAG="${TAG:-golddoc_full830}"
CFG="${CFG:-configs/eval_golddoc_full830.yaml}"
OUT_DIR="outputs/eval_${TAG}_shards"
mkdir -p "$OUT_DIR" "trajectories/eval_golddoc_full830"

echo "[full830] nshard=$NSHARD gpus=$GPUS cfg=$CFG"
pids=()
for ((k=0; k<NSHARD; k++)); do
  gpu="${GPU_ARR[$((k % ${#GPU_ARR[@]}))]}"
  out="$OUT_DIR/shard${k}.jsonl"
  log="$OUT_DIR/shard${k}.log"
  echo "[full830] launch shard $k/$NSHARD on GPU $gpu"
  CUDA_VISIBLE_DEVICES="$gpu" python -u scripts/eval_holdout_multi_agent.py \
    --config "$CFG" \
    --subset all \
    --shard "${k}/${NSHARD}" \
    --resume \
    --temperature 0.0 \
    --tag "$TAG" \
    --out "$out" \
    --summary "$OUT_DIR/shard${k}_summary.json" \
    >"$log" 2>&1 &
  pids+=("$!")
done

ec=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    ec=1
  fi
done
if [[ "$ec" -ne 0 ]]; then
  echo "[full830] one or more shards failed" >&2
  tail -40 "$OUT_DIR"/shard*.log || true
  exit 1
fi

python - <<PY
import json
from pathlib import Path

split = json.loads(Path("data/bc/split_ids.json").read_text())
holdout = {str(x) for x in split["holdout_ids"]}
train = {str(x) for x in split["train_ids"]}
shard_dir = Path("$OUT_DIR")
by = {}
for p in sorted(shard_dir.glob("shard*.jsonl")):
    for line in p.open():
        if not line.strip():
            continue
        r = json.loads(line)
        by[str(r["query_id"])] = r
out = Path("outputs/eval_${TAG}.jsonl")
out.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in by.values()), encoding="utf-8")

def acc(rows):
    n = len(rows)
    c = sum(1 for r in rows if r.get("correct") and r.get("error") is None)
    scored = [r for r in rows if r.get("error") is None]
    ns = len(scored)
    cs = sum(1 for r in scored if r.get("correct"))
    return {"n": n, "n_scored": ns, "n_correct": cs, "accuracy": cs / ns if ns else 0.0}

all_rows = list(by.values())
hold_rows = [r for r in all_rows if str(r.get("query_id")) in holdout]
train_rows = [r for r in all_rows if str(r.get("query_id")) in train]
summary = {
    "out": str(out),
    "subset": "all",
    "tag": "$TAG",
    "main_adapter": "checkpoints/bc_main",
    "sub_adapter": "checkpoints/bc_sub_golddoc",
    "snippet_max_tokens": 512,
    "n_merged": len(by),
    "overall": acc(all_rows),
    "holdout": acc(hold_rows),
    "train": acc(train_rows),
}
Path("outputs/eval_${TAG}_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("FULL830_EVAL_DONE")
PY
