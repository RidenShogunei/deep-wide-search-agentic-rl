# 实验记录：Multihop Process-Reward Alternating GRPO（长跑）

> 日期：2026-08-03 ~ 2026-08-04  
> 状态：**已中止**（计划 12 epoch，完成 0–3 并进入 epoch 4 后手动停止）  
> 配置：`configs/exp_alternating_multihop_long.yaml`  
> 结论：**过程奖励长跑未形成有效策略更新**；小 eval 准确率始终 0；宜停，优先改奖励可区分度 / GRPO 更新幅度。

---

## 1. 动机

此前 holdout 最优为 **旧 Main + Sub multihop SFT：12/166 = 7.2%**。失败分析表明瓶颈是「不会多跳检索」（constraint-stacking，而非 entity discovery → re-search）。

本实验目标：在 **Alternating GRPO + veRL core_algos** 上，用过程项强化多跳行为，并写丰富过程日志观察趋势：

\[
R = \mathrm{ans}
  + \alpha_{\mathrm{gdoc}}\cdot\mathrm{gold\_doc\_hit}
  + \alpha_{\mathrm{ent}}\cdot\mathrm{entity\_frac}
  + \alpha_{\mathrm{hop}}\cdot\mathrm{hop}
  + \alpha_{\mathrm{ret}}\cdot\mathrm{retrieval\_hit}
  + \alpha_{\mathrm{nov}}\cdot\mathrm{novel\_frac}
  - \lambda\cdot\mathrm{cost}
\]

Hot-start：**`checkpoints/bc_main` + `checkpoints/bc_sub_multihop`**（与 holdout 最优组合一致）。

---

## 2. 设置

| 项 | 值 |
|----|-----|
| 模型 | Qwen3.5-9B DualLoRA（r=8, α=16） |
| 数据 | train split 664（`data/bc/split_ids.json`） |
| 工具 | BM25 search-only，k=5，snippet 512，无 `get_document` |
| 协议 | `multihop_search=true`，`enforce_query_guards=true` |
| 交替 | 每 epoch：冻 Main 更 Sub → 冻 Sub 更 Main |
| 规模 | 12 epochs，`tasks_per_step=6`，`group_size=4`，`eval_n=8` |
| 预算 | `initial_budget=12`，`sub_max_turns=6`，`max_main_rounds=3` |
| 过程 α | gdoc 0.40 / entity 0.15 / hop 0.15 / ret 0.15 / novel 0.10；λ=0.05 |
| GRPO | veRL `compute_grpo_outcome_advantage` + `compute_policy_loss` |
| 存盘 | `ckpt_save_every=4`；latest + best 覆盖写 |

### 2.1 运行与 OOM 修复

1. **第一次启动**（~2026-08-03 23:52）：约 1.8h 后在首个 Sub GRPO `log_softmax` **CUDA OOM**（batch 内长序列计算图同时保留）。归档：`outputs/rl_mh_long_oom_bak/`。
2. **修复**：`rl/grpo_verl.py` 改为 **microbatch 前向+反传**（默认 mb=1）+ `empty_cache`；配置改为 `grpo_microbatch_size=1`，`grpo_max_seq_len=768`，`grpo_max_response_len=384`。
3. **重跑**（2026-08-04 01:39，PID 3319998，`CUDA_VISIBLE_DEVICES=0`）：GRPO 可完成；至 16:20 手动 kill。

---

## 3. 进度与产物

| | |
|--|--|
| 完成 epoch | **0–3 完整**；epoch 4 仅完成 Sub 更新 + 部分 Main rollout |
| 策略版本（完整 epoch 末） | Main/Sub **v4**（ep3 ckpt）；日志显示 Sub 已到 v5（ep4） |
| 运行时长 | 约 **14.5h**（重跑段） |
| 训练日志 | `outputs/rl_mh_long_train.log` |
| 过程汇总 | `outputs/rl_mh_long/process/rl_process_epochs.jsonl`（4 行） |
| 逐条 rollout | `outputs/rl_mh_long/process/rl_process_rollouts.jsonl`（256 行） |
| 小 eval | `outputs/rl_mh_long/eval_alternating_{0..3}.json` |
| Checkpoint | `checkpoints/rl_main_mh` / `rl_sub_mh`（v4）；`*_best`（acc 恒为 0，按 best 逻辑覆盖） |

**未跑：** 完整 166 holdout；`train_alternating_summary.json`（中途停止未写出）。

---

## 4. 结果

### 4.1 Epoch 汇总

| epoch | train ans | train gdoc | train hop | train R | eval acc (n=8) | eval hop | eval R | GRPO loss（量级） |
|------:|----------:|-----------:|----------:|--------:|---------------:|---------:|-------:|-------------------|
| 0 | 0.375 | 0.250 | 0.750 | 0.680 | **0** | 0.625 | 0.150 | ~1e-7 |
| 1 | 0.125 | 0.333 | 0.458 | 0.397 | **0** | 0.875 | 0.214 | ~1e-7 |
| 2 | 0.167 | 0.229 | 0.667 | 0.440 | **0** | 0.750 | 0.177 | ~1e-8 |
| 3 | 0.104 | 0.229 | 0.688 | 0.386 | **0** | 0.625 | 0.142 | ~1e-8 |

小 eval（8 题）全程 **0 正确**；train 指标波动大、无稳定上升趋势 → 主要是 **6×4 抽题噪声**。

### 4.2 诊断：为什么「没起伏」

1. **策略几乎没更新**  
   `sub_grpo` / `main_grpo` 的 `loss` 与 `mean_advantage` 均在 **1e-7～1e-8**，数值上等同空步。

2. **组内相对优势在塌缩**  
   同题 `group_size=4` 的 within-group reward std：ep0 ≈ **0.29** → ep3 ≈ **0.07～0.12**。组内越齐，GRPO 信号越弱。

3. **过程项几乎不拉开奖励**（全量 256 rollout 相关）  
   - `corr(R, answer_score) ≈ 0.90`  
   - `corr(R, gold_doc_hit) ≈ 0.68`  
   - `corr(R, retrieval_hit) ≈ 0.56`  
   - `corr(R, hop_occurred) ≈ 0.12`  
   - `corr(R, entity_query_frac) ≈ 0.02`，`novel ≈ 0`  

   多数轨迹已有 hop/entity，「人人有分」→ 过程 α 主要抬高绝对 R，不改变组内排序。

4. **截断序列可能削弱 credit**  
   OOM 修复后 `max_seq_len=768` / response 384，长工具上下文大量左截断，token-level GRPO 更难对齐「哪次 search 导致 gdoc/hop」。

### 4.3 与既有基线对照（未在本 run 复测 holdout）

| 设置 | Holdout Acc |
|------|-------------|
| BC v5 Main+Sub | 7/166 = 4.2% |
| Naive Alternating RL | 4.2% |
| Retrieval-hit RL | 8/166 = 4.8% |
| **旧 Main + Sub multihop SFT（当前最优）** | **12/166 = 7.2%** |
| Main+Sub 双 multihop SFT | 9/166 = 5.4% |
| 本 run（过程 RL，未满程） | 小 eval 0/8；**holdout 未评** |

---

## 5. 实现落点（便于复现/对照）

| 模块 | 路径 |
|------|------|
| 配置 | `configs/exp_alternating_multihop_long.yaml` |
| 过程奖励 / metrics | `rl/reward.py`（`compute_process_metrics`） |
| 过程日志 | `rl/process_log.py` |
| GRPO + microbatch | `rl/grpo_verl.py` |
| Worker 接线 | `rl/workers.py`（`grpo_microbatch_size`） |
| 交替训练 | `rl/alternating_trainer.py` |
| Multihop 协议 | `multi_agent/search_state.py`、prompts、wrapper |

启动命令（历史）：

```bash
conda activate Multi_ScienceWorld
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/train_rl.py --config configs/exp_alternating_multihop_long.yaml
```

---

## 6. 结论与建议

**结论：** 在当前过程奖励形状 + 截断 GRPO 下，长跑 **不能** 指望靠时间堆出多跳能力；日志显示行为与准确率均无学习曲线。

**建议下一刀（若继续 RL）：**

1. **奖励**：hop/entity 改为稀疏 / 条件项（例如仅在 `ans=0` 且相对同组更优时给；或要求 entity query 后接 novel re-search）；提高 `α_gdoc`，降低「人人有」的 hop/entity。
2. **GRPO**：检查截断前后 logprob 对齐；考虑更大 `group_size`、略高温度、或提高有效学习率；确认 advantage 非数值噪声。
3. **评测**：不要依赖 `eval_n=8`；用固定 holdout 子集或全 166 才能判涨跌。
4. **短期保底**：线上继续用 **`bc_main` + `bc_sub_multihop`**（7.2%），不要默认切到本 run 的 `rl_*_mh`。

**决策：** 本实验 **停止**；产物保留作负结果记录。
