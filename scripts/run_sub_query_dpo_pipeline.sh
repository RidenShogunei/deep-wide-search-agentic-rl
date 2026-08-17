#!/usr/bin/env bash
# Phase 8.2: build Sub query pref (snip2048) → DPO → holdout transfer eval.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p data/bc outputs checkpoints trajectories/eval_sub_query_dpo_holdout

LIMIT="${LIMIT:-0}"
N_SHARDS="${N_SHARDS:-7}"
GROUP_SIZE="${GROUP_SIZE:-6}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

if [[ "$SKIP_BUILD" != "1" ]]; then
  rm -f data/bc/sub_query_pref_shard*.jsonl
  for s in $(seq 0 $((N_SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES=$s python -u scripts/build_sub_query_pref.py \
      --config configs/eval_iface_snip2048_holdout.yaml \
      --group-size "$GROUP_SIZE" \
      --limit "$LIMIT" \
      --shard ${s}/${N_SHARDS} \
      --require-snip-diff \
      --out "data/bc/sub_query_pref_shard${s}.jsonl" \
      --summary "outputs/sub_query_pref_shard${s}_summary.json" \
      2>&1 | tee "outputs/build_sub_query_pref_shard${s}.log" &
  done
  wait
  export N_SHARDS
  python3 - <<PY
import json, os
from pathlib import Path
n_shards = int(os.environ.get("N_SHARDS", "4"))
rows=[]
for s in range(n_shards):
    p=Path(f"data/bc/sub_query_pref_shard{s}.jsonl")
    if not p.exists():
        continue
    for line in p.open():
        rows.append(json.loads(line))
seen=set(); uniq=[]
for r in rows:
    q=str(r.get("query_id"))
    if q in seen:
        continue
    seen.add(q); uniq.append(r)
out=Path("data/bc/sub_query_pref.jsonl")
with out.open("w") as f:
    for r in uniq:
        f.write(json.dumps(r, ensure_ascii=False)+"\n")
n=len(uniq)
c=sum(1 for r in uniq if (r.get("chosen_metrics") or {}).get("answer_in_snippets"))
rj=sum(1 for r in uniq if (r.get("rejected_metrics") or {}).get("answer_in_snippets"))
summary={
  "out": str(out),
  "n_pairs": n,
  "frac_chosen_answer_in_snippets": c/n if n else 0,
  "frac_rejected_answer_in_snippets": rj/n if n else 0,
}
Path("outputs/sub_query_pref_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
  echo "BUILD_SUB_QUERY_PREF_DONE"
fi

if [[ "$SKIP_TRAIN" != "1" ]]; then
  CUDA_VISIBLE_DEVICES=0 python -u bc/train_sub_query_dpo.py \
    --config configs/bc_sub_query_dpo.yaml \
    2>&1 | tee outputs/train_sub_query_dpo.log
  echo "TRAIN_SUB_QUERY_DPO_DONE"
fi

if [[ "$SKIP_EVAL" != "1" ]]; then
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s python -u scripts/eval_holdout_multi_agent.py \
      --config configs/eval_sub_query_dpo_holdout.yaml \
      --shard ${s}/4 \
      --temperature 0.0 \
      --tag sub_query_dpo \
      --out "outputs/eval_sub_query_dpo_holdout_shard${s}.jsonl" \
      --summary "outputs/eval_sub_query_dpo_holdout_shard${s}_summary.json" \
      2>&1 | tee "outputs/eval_sub_query_dpo_holdout_shard${s}.log" &
  done
  wait
  python3 - <<'PY'
import json
from pathlib import Path
rows=[]
for s in range(4):
    p=Path(f'outputs/eval_sub_query_dpo_holdout_shard{s}.jsonl')
    for line in p.open():
        rows.append(json.loads(line))
rows.sort(key=lambda r: int(r['query_id']) if str(r.get('query_id','')).isdigit() else 10**9)
out=Path('outputs/eval_sub_query_dpo_holdout.jsonl')
with out.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False)+'\n')
scored=[r for r in rows if not r.get('error')]
acc=sum(1 for r in scored if r.get('correct'))/len(scored) if scored else 0
summary={
  'out': str(out),
  'n_rows': len(rows),
  'n_scored': len(scored),
  'n_correct': sum(1 for r in scored if r.get('correct')),
  'accuracy': acc,
  'tag': 'sub_query_dpo',
  'main_adapter': 'checkpoints/bc_main',
  'sub_adapter': 'checkpoints/bc_sub_query_dpo',
  'snippet_max_tokens': 2048,
}
Path('outputs/eval_sub_query_dpo_holdout_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
  python -u scripts/analyze_iface_eval.py \
    --baseline outputs/eval_iface_snip2048_holdout.jsonl \
    --arms outputs/eval_sub_query_dpo_holdout.jsonl \
    --out outputs/sub_query_dpo_transfer_summary.json
  echo "SUB_QUERY_DPO_PIPELINE_DONE"
fi
