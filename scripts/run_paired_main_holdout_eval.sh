#!/usr/bin/env bash
# Paired holdout: live Main-EM-best + frozen Sub (4 shards) + fixed-evidence arms.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p outputs trajectories/eval_main_only_em_live_holdout

# Live full-pipeline shards (GPU 0-3)
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s python -u scripts/eval_holdout_multi_agent.py \
    --config configs/eval_main_only_em_live_holdout.yaml \
    --shard ${s}/4 \
    --temperature 0.0 \
    --tag live_em \
    --out outputs/eval_main_only_em_live_holdout_shard${s}.jsonl \
    --summary outputs/eval_main_only_em_live_holdout_shard${s}_summary.json \
    --reports-out outputs/eval_main_only_em_live_reports_shard${s}.jsonl \
    2>&1 | tee outputs/eval_main_only_em_live_holdout_shard${s}.log &
done

# Fixed gold ANSWER-only: Main-EM-best then BC Main on GPU 4 (serial; avoids busy 5/6)
(
  CUDA_VISIBLE_DEVICES=4 python -u scripts/eval_holdout_multi_agent.py \
    --config configs/eval_main_only_em_fixed_holdout.yaml \
    --fixed-reports data/bc/fixed_main_reports.jsonl \
    --temperature 0.0 \
    --tag fixed_em \
    --out outputs/eval_main_only_em_fixed_holdout.jsonl \
    --summary outputs/eval_main_only_em_fixed_holdout_summary.json \
    2>&1 | tee outputs/eval_main_only_em_fixed_holdout.log

  CUDA_VISIBLE_DEVICES=4 python -u scripts/eval_holdout_multi_agent.py \
    --config configs/eval_bc_main_fixed_holdout.yaml \
    --fixed-reports data/bc/fixed_main_reports.jsonl \
    --temperature 0.0 \
    --tag fixed_bc \
    --out outputs/eval_bc_main_fixed_holdout.jsonl \
    --summary outputs/eval_bc_main_fixed_holdout_summary.json \
    2>&1 | tee outputs/eval_bc_main_fixed_holdout.log
) &

wait
echo "ALL_PAIRED_EVAL_ARMS_DONE"

# Merge live shards
python - <<'PY'
import json
from pathlib import Path
rows=[]
for s in range(4):
    p=Path(f'outputs/eval_main_only_em_live_holdout_shard{s}.jsonl')
    for line in p.open():
        rows.append(json.loads(line))
rows.sort(key=lambda r: int(r['query_id']) if str(r.get('query_id','')).isdigit() else 10**9)
out=Path('outputs/eval_main_only_em_live_holdout.jsonl')
with out.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False)+'\n')
scored=[r for r in rows if not r.get('error')]
acc=sum(1 for r in scored if r.get('correct'))/len(scored) if scored else 0
summary={
  'out': str(out),
  'n_rows': len(rows),
  'n_scored': len(scored),
  'accuracy': acc,
  'main_adapter': 'checkpoints/rl_main_only_em_full_best',
  'sub_adapter': 'checkpoints/bc_sub_golddoc',
  'tag': 'live_em',
}
Path('outputs/eval_main_only_em_live_holdout_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# merge reports
rep_out=Path('outputs/eval_main_only_em_live_reports.jsonl')
with rep_out.open('w') as f:
    for s in range(4):
        p=Path(f'outputs/eval_main_only_em_live_reports_shard{s}.jsonl')
        if p.exists():
            f.write(p.read_text())
print('reports', sum(1 for _ in rep_out.open()))
PY
