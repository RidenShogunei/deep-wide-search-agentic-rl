#!/usr/bin/env bash
# Sharded oracle-subgoal → live Sub diagnosis on live_em failures.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p outputs

for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s python -u scripts/diag_oracle_subgoal_sub_only.py \
    --live-jsonl outputs/eval_main_only_em_live_holdout.jsonl \
    --shard ${s}/4 \
    --max-goals 2 \
    --tool-budget 4 \
    --temperature 0.0 \
    --out outputs/diag_oracle_subgoal_shard${s}.jsonl \
    --summary outputs/diag_oracle_subgoal_shard${s}_summary.json \
    2>&1 | tee outputs/diag_oracle_subgoal_shard${s}.log &
done
wait
echo "ALL_ORACLE_SHARDS_DONE"

python - <<'PY'
import json
from collections import Counter
from pathlib import Path

rows=[]
for s in range(4):
    p=Path(f'outputs/diag_oracle_subgoal_shard{s}.jsonl')
    if not p.exists():
        continue
    for line in p.open():
        rows.append(json.loads(line))
rows.sort(key=lambda r: int(r['query_id']) if str(r.get('query_id','')).isdigit() else 10**9)
out=Path('outputs/diag_oracle_subgoal.jsonl')
with out.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False)+'\n')

def hist(key):
    c=Counter(); n=n_g=n_s=n_r=n_d=0
    for r in rows:
        m=r.get(key) or {}
        if not m: continue
        n+=1
        c[str(m.get('first_loss_stage') or 'unknown')]+=1
        n_g += int(bool(m.get('answer_in_goal')))
        n_s += int(bool(m.get('answer_in_snippets')))
        n_r += int(bool(m.get('answer_in_report')))
        n_d += int(float(m.get('gold_doc_hit') or 0)>=0.5)
    return {
        'n': n,
        'first_loss_stage': dict(c),
        'frac_answer_in_goal': n_g/n if n else 0,
        'frac_answer_in_snippets': n_s/n if n else 0,
        'frac_answer_in_report': n_r/n if n else 0,
        'frac_gold_doc_hit': n_d/n if n else 0,
    }

summary={
    'out': str(out),
    'n_rows': len(rows),
    'live_path': hist('live_path'),
    'oracle_path': hist('oracle_path'),
    'training_split_hint': {
        'if_lost_at_retrieval_dominates': 'train Sub retrieval / query (golddoc search-step)',
        'if_lost_at_report_dominates': 'train Sub report generation given snippets',
    },
}
Path('outputs/diag_oracle_subgoal_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
