#!/usr/bin/env bash
# Phase 8: freeze Main+Sub; live retrieval interface ablation on holdout.
# Arms: snip2048 | autodoc(query-window) | getdoc(prompt)
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p outputs \
  trajectories/eval_iface_snip2048_holdout \
  trajectories/eval_iface_autodoc_holdout \
  trajectories/eval_iface_getdoc_holdout

run_arm() {
  local cfg="$1"
  local tag="$2"
  local base_gpu="$3"  # start GPU index; uses 4 consecutive GPUs
  for s in 0 1 2 3; do
    local gpu=$((base_gpu + s))
    CUDA_VISIBLE_DEVICES=$gpu python -u scripts/eval_holdout_multi_agent.py \
      --config "$cfg" \
      --shard ${s}/4 \
      --temperature 0.0 \
      --tag "$tag" \
      --out "outputs/eval_${tag}_holdout_shard${s}.jsonl" \
      --summary "outputs/eval_${tag}_holdout_shard${s}_summary.json" \
      2>&1 | tee "outputs/eval_${tag}_holdout_shard${s}.log" &
  done
}

merge_arm() {
  local tag="$1"
  python - <<PY
import json
from pathlib import Path
tag = "$tag"
rows = []
for s in range(4):
    p = Path(f"outputs/eval_{tag}_holdout_shard{s}.jsonl")
    if not p.exists():
        continue
    for line in p.open():
        rows.append(json.loads(line))
rows.sort(key=lambda r: int(r["query_id"]) if str(r.get("query_id", "")).isdigit() else 10**9)
out = Path(f"outputs/eval_{tag}_holdout.jsonl")
with out.open("w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
scored = [r for r in rows if not r.get("error")]
acc = sum(1 for r in scored if r.get("correct")) / len(scored) if scored else 0.0
summary = {
    "out": str(out),
    "n_rows": len(rows),
    "n_scored": len(scored),
    "accuracy": acc,
    "n_correct": sum(1 for r in scored if r.get("correct")),
    "tag": tag,
}
Path(f"outputs/eval_{tag}_holdout_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
}

# Sequential arms to avoid GPU OOM (7 GPUs; each arm needs 4).
# Arm A: longer snippets
run_arm configs/eval_iface_snip2048_holdout.yaml iface_snip2048 0
wait
merge_arm iface_snip2048

# Arm B: auto-append query-window passages (deterministic get_document)
run_arm configs/eval_iface_autodoc_holdout.yaml iface_autodoc 0
wait
merge_arm iface_autodoc

# Arm C: enable get_document in prompt/tools
run_arm configs/eval_iface_getdoc_holdout.yaml iface_getdoc 0
wait
merge_arm iface_getdoc

python -u scripts/analyze_iface_eval.py \
  --baseline outputs/eval_golddoc_holdout.jsonl \
  --arms outputs/eval_iface_snip2048_holdout.jsonl \
         outputs/eval_iface_autodoc_holdout.jsonl \
         outputs/eval_iface_getdoc_holdout.jsonl \
  --out outputs/iface_ablation_summary.json

echo "IFACE_ABLATION_DONE"
