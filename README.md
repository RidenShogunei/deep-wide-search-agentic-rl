# Deep-Wide Search Agentic RL

BrowseComp-Plus multi-agent search with **Main Planner + Sub Executor**, LoRA SFT (BC),
and **alternating GRPO** via veRL `core_algos` (no custom GRPO math).

```
Task → Main (ANSWER | SPAWN) → Sub (search / browse / report) → Main answer
              └─ AlternatingTrainer: freeze Main → GRPO Sub; freeze Sub → GRPO Main
```

Default model: **Qwen/Qwen3.5-9B** + LoRA.

**实验结论与推荐权重：** 见 [`docs/EXPERIMENT_SUMMARY.md`](docs/EXPERIMENT_SUMMARY.md)。  
生产锚点（官方对齐 snip512 + Exact Match）：`checkpoints/bc_main` + `bc_sub_golddoc`（或 `bc_sub_multihop`）→ holdout **12/166 ≈ 7.2%**。  
失败实验代码快照：分支 `archive/failed-experiments`。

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

SFT uses **our** `bc/train_bc.py` (Transformers + PEFT + Accelerate), **not** veRL.
veRL is only used later for GRPO (`rl/grpo_verl.py`).

```bash
# Preferred for Sub: official runs → Sub demos (**train split only**, drops answer leaks)
python bc/convert_runs_to_sub_sft.py \
  --runs data/decrypted_run_files/bm25/gpt5.jsonl \
  --out data/bc/sub_sft.jsonl --n 200
# Split file: data/bc/split_ids.json (80% train / 20% holdout). Never train on holdout.

# Main still uses gold-evidence teacher (or extend similarly later)
python bc/build_dataset.py --n 64   # also writes data/bc/main_sft.jsonl

# Single GPU
CUDA_VISIBLE_DEVICES=1 python bc/train_bc.py --config configs/bc_sub.yaml

# Multi GPU (e.g. 4× A100)
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --mixed_precision bf16 \
  bc/train_bc.py --config configs/bc_sub.yaml

python bc/train_bc.py --config configs/bc_main.yaml
# → checkpoints/bc_main/ , checkpoints/bc_sub/
```

> Official runs are single-agent `search` trajectories. `convert_runs_to_sub_sft.py`
> cuts them into Main-like goals + Sub tool turns + JSON reports (optionally adds
> `get_document` on the top hit so the Sub protocol matches our runtime).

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
native_ma/               # native Main–Sub distillation (Harness + MiniMax)
scripts/native_ma/       # smoke / pilot / report
rl/                      # workers, AlternatingTrainer, veRL GRPO, eval
envs/browsecomp_plus/    # frozen BrowseComp-Plus adapter (do not rewrite core)
configs/                 # bc_*, exp_*, train_grpo_*, multi_agent, native_ma_*
third_party/BrowseComp-Plus/
```

Artifacts (`data/`, `indexes/`, `checkpoints/`, `trajectories/`, `outputs/`) are gitignored.

**Native multi-agent distillation (research):** see
[`docs/native_multiagent_distillation.md`](docs/native_multiagent_distillation.md).
Does not replace the old `bc/convert_runs_*` pipeline.

---

## veRL usage (Route B)

We **do not fork veRL**. GRPO math comes from `verl.trainer.ppo.core_algos`
(`rl/grpo_verl.py`). Optional faster rollout is planned as a pluggable backend
(`rl/verl_bridge/`, see `docs/ROUTE_B_VERL_BRIDGE.md`): Main/Sub protocol and
alternating updates stay in this repo.

## Citation

- BrowseComp-Plus: https://arxiv.org/abs/2508.06600  
- veRL: https://github.com/volcengine/verl
