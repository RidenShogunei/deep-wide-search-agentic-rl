# Deep-Wide Search Agentic RL

Phase 1: **BrowseComp-Plus + veRL** single-agent RL baseline.

```
Question → Search → Browse (get_document) → Answer → Reward → GRPO update
```

## What this repo does

- Uses **veRL** for rollout / logprob / advantage / optimizer / checkpoint (no custom PPO/GRPO).
- Integrates real **[BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus)** (fixed ~100K corpus): `search`, `get_document`, evaluator.
- Trains a **single agent** with **Qwen + LoRA**.
- Saves trajectories with `episode_id`, `question`, `actions`, `tool_calls`, `response`, `reward`, `cost`.

## Quick start

```bash
# 1) deps
pip install -r requirements.txt
# install veRL separately if needed: pip install verl

# 2) data + BM25 index
bash scripts/setup_data.sh

# 3) env-only smoke (no RL)
python scripts/smoke_rollout.py

# 4) Phase-1 acceptance
python train.py
```

## Layout

```
train.py
configs/
envs/browsecomp_plus/
agent_loop/
reward/
scripts/
third_party/BrowseComp-Plus/   # submodule
trajectories/
checkpoints/
```

## Citation

BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
veRL: https://github.com/volcengine/verl
