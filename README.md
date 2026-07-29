# Deep-Wide Search Agentic RL

Phase 1: BrowseComp-Plus + veRL single-agent GRPO smoke.  
Phase 2: **Main Planner + Sub Executor** multi-agent wrapper + BC (no RL).

```
Task → Main (ANSWER|SPAWN) → Sub (search/browse/report) → Main synthesis → Answer
```

## What this repo does

- Uses **veRL** for Phase-1 GRPO smoke (`train.py`).
- Keeps **BrowseComp-Plus** env frozen; Phase-2 only adds a Multi-Agent Wrapper.
- Dual LoRA on one Qwen base: `theta_main` / `theta_sub`, saved independently under `checkpoints/bc_main` and `checkpoints/bc_sub`.
- BC teacher builds Main/Sub SFT data from BrowseComp-Plus gold evidence; checkpoints loadable via `DualLoRAModel.load_adapter` (veRL-worker ready).

## Quick start

```bash
conda activate Multi_ScienceWorld
export HF_ENDPOINT=https://hf-mirror.com
export JAVA_HOME=...   # required by Pyserini/Lucene

pip install -r requirements.txt
bash scripts/setup_data.sh

# Phase-1 single-agent GRPO smoke
CUDA_VISIBLE_DEVICES=0 python train.py

# Phase-2 BC
python bc/build_dataset.py --n 32
CUDA_VISIBLE_DEVICES=1 python bc/train_bc.py --config configs/bc_main.yaml
CUDA_VISIBLE_DEVICES=1 python bc/train_bc.py --config configs/bc_sub.yaml

# Phase-2 acceptance episode
CUDA_VISIBLE_DEVICES=1 python scripts/run_multi_agent_episode.py
```

## Phase-2 acceptance

`python scripts/run_multi_agent_episode.py` must show:

Main SPAWN → Sub `search` → Sub report → Main ANSWER

Trajectory fields: `episode_id`, `role`, `agent_id`, `round_id`, `observation`, `action`, `tool_calls`, `report`, `reward`.

## Layout

```
train.py                          # Phase-1 GRPO smoke
multi_agent/                       # Main/Sub wrapper + dual LoRA
bc/                               # teacher + SFT
scripts/run_multi_agent_episode.py
envs/browsecomp_plus/             # frozen BrowseComp-Plus adapter
configs/
checkpoints/bc_main|bc_sub/
trajectories/multi_agent/
third_party/BrowseComp-Plus/
```

## Citation

BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
veRL: https://github.com/volcengine/verl
