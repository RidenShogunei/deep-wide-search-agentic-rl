# Deep-Wide Search Agentic RL

BrowseComp-Plus multi-agent search with **Main Planner + Sub Executor**, LoRA SFT (BC),
and **alternating GRPO** via veRL `core_algos` (no custom GRPO math).

```
Task → Main (ANSWER | SPAWN) → Sub (search / browse / report) → Main answer
              └─ AlternatingTrainer: freeze Main → GRPO Sub; freeze Sub → GRPO Main
```

Default model: **Qwen/Qwen3.5-9B** + LoRA.

---

## Setup

```bash
# Load conda (needed in fresh terminals)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld

cd ~/deep-wide-search-agentic-rl
export HF_ENDPOINT=https://hf-mirror.com
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))   # Pyserini/Lucene
export CUDA_VISIBLE_DEVICES=1

pip install -r requirements.txt
bash scripts/setup_data.sh   # BrowseComp-Plus decrypt + BM25 index (skip if already done)
```

Optional env-only check (no LLM):

```bash
python scripts/smoke_rollout.py
```

---

## Pipeline

### 1) Single-agent GRPO (optional smoke)

```bash
python train.py
# → checkpoints/smoke_grpo/ , prints TRAIN_OK
```

### 2) Behavioral cloning (SFT)

```bash
python bc/build_dataset.py --n 32
python bc/train_bc.py --config configs/bc_main.yaml
python bc/train_bc.py --config configs/bc_sub.yaml
# → checkpoints/bc_main/ , checkpoints/bc_sub/
```

Multi-agent episode check:

```bash
python scripts/run_multi_agent_episode.py
# → MULTI_AGENT_OK  (SPAWN → Sub search → report → ANSWER)
```

### 3) Alternating Main/Sub RL

```bash
python scripts/train_rl.py --config configs/exp_alternating.yaml
# → checkpoints/rl_main/ , checkpoints/rl_sub/
# → outputs/eval_alternating_*.json
# → ALTERNATING_RL_OK
```

Other Phase-3 modes:

| Config | Behavior |
|--------|----------|
| `configs/exp_single.yaml` | Single agent (Phase-1 style) |
| `configs/exp_shared.yaml` | One LoRA shared by Main+Sub |
| `configs/exp_independent.yaml` | Dual LoRA, sequential update, no freeze |
| `configs/exp_alternating.yaml` | Dual LoRA + freeze schedule (paper) |

After BC on 9B, set in the RL yaml:

```yaml
main_adapter: checkpoints/bc_main
sub_adapter: checkpoints/bc_sub
```

---

## Reward & metrics

- Episode reward: `R = answer_score − λ · cost`,  
  `cost = (n_search + n_get_document) / cost_norm`
- Eval JSON: answer accuracy, search/token cost, spawn count, search depth/width

---

## Layout

```
train.py                 # Phase-1 single-agent GRPO
scripts/train_rl.py      # Phase-3 RL entry
scripts/setup_data.sh
scripts/smoke_rollout.py # env/tools check
scripts/run_multi_agent_episode.py
bc/                      # teacher + LoRA SFT
multi_agent/             # Main/Sub wrapper, DualLoRA, trajectories
rl/                      # workers, AlternatingTrainer, veRL GRPO, eval
envs/browsecomp_plus/    # frozen BrowseComp-Plus adapter (do not rewrite core)
configs/                 # bc_*, exp_*, train_grpo_*, multi_agent
third_party/BrowseComp-Plus/
```

Artifacts (`data/`, `indexes/`, `checkpoints/`, `trajectories/`, `outputs/`) are gitignored.

---

## Citation

- BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
- veRL: https://github.com/volcengine/verl
