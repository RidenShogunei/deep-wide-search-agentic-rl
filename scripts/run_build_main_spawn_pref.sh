#!/usr/bin/env bash
# Build Main SPAWN preference data (4 GPU shards) with frozen Sub.
set -euo pipefail
cd /home/jinxu/deep-wide-search-agentic-rl
source /home/jinxu/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p outputs data/bc

K=${GROUP_SIZE:-4}
LIMIT=${LIMIT:-0}

for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s python -u scripts/build_main_spawn_pref.py \
    --group-size "$K" \
    --shard ${s}/4 \
    --limit "$LIMIT" \
    --out outputs/main_spawn_pref_shard${s}.jsonl \
    --candidates-out outputs/main_spawn_pref_candidates_shard${s}.jsonl \
    --summary outputs/main_spawn_pref_shard${s}_summary.json \
    2>&1 | tee outputs/main_spawn_pref_shard${s}.log &
done
wait

python - <<'PY'
import json
from pathlib import Path
rows=[]
cands=[]
for s in range(4):
    p=Path(f'outputs/main_spawn_pref_shard{s}.jsonl')
    if p.exists():
        rows += [json.loads(l) for l in p.open()]
    c=Path(f'outputs/main_spawn_pref_candidates_shard{s}.jsonl')
    if c.exists():
        cands += [json.loads(l) for l in c.open()]
rows.sort(key=lambda r: int(r['query_id']) if str(r.get('query_id','')).isdigit() else 10**9)
out=Path('data/bc/main_spawn_pref.jsonl')
with out.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False)+'\n')
with Path('outputs/main_spawn_pref_candidates.jsonl').open('w') as f:
    for r in cands:
        f.write(json.dumps(r, ensure_ascii=False)+'\n')
n=len(rows) or 1
summary={
  'n_pairs': len(rows),
  'n_candidate_questions': len(cands),
  'frac_chosen_snip': sum(1 for p in rows if (p.get('chosen_metrics') or {}).get('answer_in_snippets'))/n,
  'frac_chosen_report': sum(1 for p in rows if (p.get('chosen_metrics') or {}).get('answer_in_report'))/n,
  'out': str(out),
}
Path('outputs/main_spawn_pref_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
echo "SPAWN_PREF_SHARDS_MERGED"
