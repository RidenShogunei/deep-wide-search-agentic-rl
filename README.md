# Deep-Wide Search Agentic RL

Phase 1: BrowseComp-Plus + veRL single-agent GRPO smoke.  
Phase 2: Main Planner + Sub Executor multi-agent wrapper + BC (no RL).  
Phase 3: **Alternating Main/Sub Agentic RL** (veRL GRPO).

```
Task → Main (ANSWER|SPAWN) → Sub (search/browse/report) → Main synthesis → Answer
         └─ AlternatingTrainer: freeze Main→GRPO Sub; freeze Sub→GRPO Main
```

## What this repo does

- Uses **veRL** `core_algos` for GRPO (advantage + policy loss); no custom GRPO math.
- Keeps **BrowseComp-Plus** env frozen; multi-agent + RL sit in wrapper / `rl/`.
- Dual LoRA: `theta_main` / `theta_sub` with independent optimizers and checkpoints.
- Reward: `R = answer_score − λ · cost` with `cost = (n_search + n_get_document) / cost_norm`.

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

# Phase-3 alternating Main/Sub GRPO
CUDA_VISIBLE_DEVICES=1 python scripts/train_rl.py --config configs/exp_alternating.yaml
# Also: configs/exp_single.yaml | exp_shared.yaml | exp_independent.yaml
```

## Phase-3 acceptance

`python scripts/train_rl.py --config configs/exp_alternating.yaml` must:

1. Load BrowseComp-Plus + BM25 tools  
2. Run Main/Sub rollouts via wrapper  
3. One alternating epoch (Sub GRPO then Main GRPO via veRL)  
4. Save `checkpoints/rl_main/` and `checkpoints/rl_sub/`  
5. Write `outputs/eval_alternating_*.json` (accuracy, search/token cost, spawn, depth, width)

Prints `ALTERNATING_RL_OK` on success.

## Phase-2 acceptance

`python scripts/run_multi_agent_episode.py` must show:

Main SPAWN → Sub `search` → Sub report → Main ANSWER

Trajectory fields: `episode_id`, `role`, `agent_id`, `round_id`, `observation`, `action`, `tool_calls`, `report`, `reward` (+ Phase-3: `policy_version`, token ids, `advantages`).

## Layout

```
train.py                          # Phase-1 GRPO smoke
scripts/train_rl.py               # Phase-3 unified RL entry
rl/                               # workers, AlternatingTrainer, reward, evaluate, grpo_verl
multi_agent/                      # Main/Sub wrapper + dual LoRA
bc/                               # teacher + SFT
configs/exp_{single,shared,independent,alternating}.yaml
envs/browsecomp_plus/             # frozen BrowseComp-Plus adapter
checkpoints/rl_main|rl_sub/
outputs/eval_*.json
third_party/BrowseComp-Plus/
```

## Citation

BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
veRL: https://github.com/volcengine/verl

## Citation

BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
veRL: https://github.com/volcengine/verl
