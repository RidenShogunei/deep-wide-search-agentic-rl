#!/usr/bin/env bash
# Multi-GPU: regen BC reports from frozen query-DPO search, then Main ANSWER-only.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

NSHARD="${NSHARD:-7}"
GPUS="${GPUS:-0,1,2,3,4,5,6}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
TRAJ="${TRAJ:-trajectories/eval_sub_query_dpo_holdout}"
SUB_ADAPTER="${SUB_ADAPTER:-checkpoints/bc_sub_golddoc}"
REPORTS_DIR="${REPORTS_DIR:-outputs/reports_qdpo_search_bc_report_shards}"
REPORTS="${REPORTS:-outputs/reports_qdpo_search_bc_report.jsonl}"
mkdir -p "$REPORTS_DIR" outputs

echo "[ablate] regen shards n=$NSHARD gpus=${GPUS}"
pids=()
for ((k=0; k<NSHARD; k++)); do
  gpu="${GPU_ARR[$((k % ${#GPU_ARR[@]}))]}"
  out="$REPORTS_DIR/shard${k}.jsonl"
  log="$REPORTS_DIR/shard${k}.log"
  echo "[ablate] launch shard $k/$NSHARD on GPU $gpu -> $out"
  CUDA_VISIBLE_DEVICES="$gpu" python -u scripts/regen_reports_fixed_search.py \
    --traj-dir "$TRAJ" \
    --sub-adapter "$SUB_ADAPTER" \
    --out "$out" \
    --metrics-out "$REPORTS_DIR/shard${k}_metrics.json" \
    --shard "${k}/${NSHARD}" \
    --resume \
    --multihop \
    --max-prompt-tokens "${MAX_PROMPT_TOKENS:-3072}" \
    --device cuda:0 \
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
  echo "[ablate] one or more regen shards failed" >&2
  tail -40 "$REPORTS_DIR"/shard*.log || true
  exit 1
fi

# Merge unique by query_id (last wins)
python - <<PY
import json
from pathlib import Path
shard_dir = Path("$REPORTS_DIR")
out = Path("$REPORTS")
by = {}
for p in sorted(shard_dir.glob("shard*.jsonl")):
    for line in p.open():
        if not line.strip():
            continue
        r = json.loads(line)
        by[str(r["query_id"])] = r
out.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in by.values()), encoding="utf-8")
snip = sum(1 for r in by.values() if r.get("answer_in_snippets"))
old = sum(1 for r in by.values() if r.get("answer_in_report_old"))
new = sum(1 for r in by.values() if r.get("answer_in_report_new"))
metrics = {
    "n": len(by),
    "frac_answer_in_snippets": snip / len(by) if by else 0.0,
    "frac_answer_in_report_old": old / len(by) if by else 0.0,
    "frac_answer_in_report_new": new / len(by) if by else 0.0,
    "n_answer_in_report_old": old,
    "n_answer_in_report_new": new,
    "out": str(out),
}
Path("outputs/reports_qdpo_search_bc_report_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print("MERGE_REPORTS_OK", len(by))
PY

echo "[ablate] Main ANSWER-only (single GPU)"
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-dummy}"
CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}" python -u scripts/eval_holdout_multi_agent.py \
  --config configs/eval_qdpo_search_bc_report_holdout.yaml \
  --fixed-reports "$REPORTS" \
  --out outputs/eval_qdpo_search_bc_report_holdout.jsonl \
  --summary outputs/eval_qdpo_search_bc_report_holdout_summary.json \
  --resume \
  --temperature 0.0

python - <<'PY'
import json
from pathlib import Path

def acc(path):
    p = Path(path)
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    return {
        "n": s.get("n_scored") or s.get("n_rows") or s.get("n"),
        "correct": s.get("n_correct"),
        "accuracy": s.get("accuracy"),
    }

out = {
    "snip2048_bc": acc("outputs/eval_iface_snip2048_holdout_summary.json"),
    "query_dpo_full": acc("outputs/eval_sub_query_dpo_holdout_summary.json"),
    "qdpo_search_bc_report": acc("outputs/eval_qdpo_search_bc_report_holdout_summary.json"),
    "report_metrics": json.loads(Path("outputs/reports_qdpo_search_bc_report_metrics.json").read_text())
    if Path("outputs/reports_qdpo_search_bc_report_metrics.json").exists() else None,
}
Path("outputs/ablate_qdpo_search_bc_report_compare.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print("ABLATE_QDPO_SEARCH_BC_REPORT_DONE")
PY
