# Deep-Wide Search Agentic RL

Phase 1: **BrowseComp-Plus + veRL** single-agent RL baseline.

```
Question → Search → Browse (get_document) → Answer → Reward → GRPO update
```

## What this repo does

- Uses **veRL** `core_algos` for GRPO advantage + policy loss / optimizer step / checkpoint (no custom PPO/GRPO math).
- Integrates real **[BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus)** (fixed ~100K Lucene BM25 corpus): `search`, `get_document`, evaluator.
- Trains a **single agent** with **Qwen + LoRA**.
- Saves trajectories with `episode_id`, `question`, `actions`, `tool_calls`, `response`, `reward`, `cost`.

## Quick start

```bash
conda activate Multi_ScienceWorld   # or your env with torch/peft/verl/pyserini
export HF_ENDPOINT=https://hf-mirror.com   # if HuggingFace is slow
export JAVA_HOME=...                       # required by Pyserini/Lucene

# 1) deps
pip install -r requirements.txt

# 2) data + BM25 index (needs third_party/BrowseComp-Plus present)
bash scripts/setup_data.sh

# 3) env-only smoke (no RL)
python scripts/smoke_rollout.py

# 4) Phase-1 acceptance
CUDA_VISIBLE_DEVICES=0 python train.py
```

## Acceptance (`python train.py`)

- loads BrowseComp-Plus tasks
- rollouts agent with real BM25 `search` (+ optional `get_document`)
- evaluator returns reward
- veRL completes one GRPO update
- writes `checkpoints/smoke_grpo/` and `trajectories/`

## Layout

```
train.py
configs/
envs/browsecomp_plus/
agent_loop/
reward/
scripts/
third_party/BrowseComp-Plus/
trajectories/
checkpoints/
```

## Citation

BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
veRL: https://github.com/volcengine/verl
