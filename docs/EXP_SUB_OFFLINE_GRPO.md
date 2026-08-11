# Offline Sub GRPO (veRL GRPO ops, no online rollout)

> 日期：2026-08-05  
> 状态：**已结束（负结果）** — v2 holdout **4/166 = 2.4%**，远低于基线 7.2%

## 动机

veRL 0.8 **无 offline DPO**；改用已有 **GRPO**（`rl/grpo_verl.py` → `core_algos`）。  
只训 Sub，固定 teacher 轨迹，组内强/弱对比保证 reward 方差。

## v1 失败原因

每步 `grpo_update` 用**当前权重**重算 `old_logprobs`，再立刻用同一权重算 `logπ` → **ratio≡1**，loss≈0，策略几乎不动。  
v1 ckpt：`checkpoints/bc_sub_offline_grpo`（勿用作主结果）。

## v2 修复

- 每个 epoch 开始时冻结 π_old 的 token logprobs 写进 episode
- `grpo_update` 优先使用 `ep["old_logprobs"]`
- LR `5e-5`；日志增加 `|A|` / `approx_kl` / `grad_norm`
- 输出：`checkpoints/bc_sub_offline_grpo_v2`
- 配置：`configs/exp_offline_sub_grpo_v2.yaml`
- 日志：`outputs/train_offline_sub_grpo_v2.log`


## 数据

```bash
python rl/build_offline_sub_buffer.py --train-split-only
```

| 项 | 值 |
|----|-----|
| 输出 | `data/bc/sub_offline_grpo_episodes.jsonl` |
| episodes | **2034** |
| groups | **624** |
| mean within-group reward std | **0.374** |
| strong / weak | hop query vs first constraint query |

## 训练

```bash
CUDA_VISIBLE_DEVICES=4 python -u rl/train_offline_sub_grpo.py \
  --config configs/exp_offline_sub_grpo.yaml
```

- 热启动：`checkpoints/bc_sub_multihop`
- 输出：`checkpoints/bc_sub_offline_grpo`
- 日志：`outputs/train_offline_sub_grpo.log`

## Holdout

```bash
CUDA_VISIBLE_DEVICES=1 python -u scripts/eval_holdout_multi_agent.py \
  --config configs/eval_offline_sub_grpo_holdout.yaml
```

对比基线：`bc_main` + `bc_sub_multihop` = **12/166 = 7.2%**


## 训练结果

- 完成 3 epoch × 78 steps = **234** GRPO updates
- mean_loss 全程 ~1e-8（策略几乎未动）
- mean_reward（buffer）≈ 0.16
- ckpt: `checkpoints/bc_sub_offline_grpo`

## Filtered BC holdout（对照）

`bc_main` + `bc_sub_multihop_filtered` = **10/166 = 6.0%**（低于 7.2% 基线）


## v2 训练结果

| epoch | mean_loss | mean_approx_kl | mean_grad_norm | mean_|A| |
|------:|----------:|---------------:|---------------:|--------:|
| 0 | -0.027 | 0.55 | 0.62 | 0.80 |
| 1 | -0.030 | 0.23 | 0.47 | 0.80 |
| 2 | -0.046 | 0.81 | 0.59 | 0.80 |

ckpt: `checkpoints/bc_sub_offline_grpo_v2`

## v2 Holdout 结果

| 设置 | Holdout Acc |
|------|-------------|
| **基线** `bc_main` + `bc_sub_multihop` | **12/166 = 7.2%** |
| Filtered BC Sub | 10/166 = 6.0% |
| Offline GRPO v1 Sub | ~1%（未完也已明显崩） |
| **Offline GRPO v2 Sub** | **4/166 = 2.4%** |

- 4 路分片并行评测，2026-08-06 22:33 合并完成
- 产物：`outputs/eval_offline_sub_grpo_v2_holdout_merged.jsonl` / `*_summary.json`
- **结论**：训练有 KL/grad 信号，但 offline hop/weak 对比把 Sub 搜坏了；**继续用基线 adapters**
