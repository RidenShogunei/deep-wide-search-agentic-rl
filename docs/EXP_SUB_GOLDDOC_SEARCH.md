# Gold-doc Search-step BC → Online Sub GRPO

> 日期：2026-08-07 ~ 2026-08-11  
> 状态：**v2_full 已跑完但过程指标退步，不作推荐**；下一步改为步级前进信号（step-progress GRPO）。

## 结果总表

| 方法 | Holdout / 过程 | 结论 |
|------|----------------|------|
| `bc_main` + `bc_sub_multihop` | **12/166 = 7.2%** | **当前可用基线** |
| Golddoc BC `bc_sub_golddoc` | 12/166 = 7.2%，mean gdoc≈0.295 | 门控过；作 RL 热启动 |
| Filtered multihop BC | ~6.0% | 差于基线 |
| Offline Sub GRPO v2 | 4/166 = 2.4% | 有害 |
| Online gdoc GRPO（空转 P2） | 曾报 16/166=9.6%，gdoc≈0.331 | **更新无效**（无 `old_logprobs` / A 广播 bug）；数字不可信 |
| Online gdoc GRPO **v2_full** | 小 eval 0–3%；train gdoc/ans **下滑** | 有真实 KL/`|A|`，但毁 BC 先验；**不推荐** |
| Alternating + hop/entity 过程奖 | 无学习（loss~1e-7） | 不采用 |

**推荐 adapters（生产/对比锚点）：** `checkpoints/bc_main` + **`bc_sub_multihop` 或 `bc_sub_golddoc`**。  
**不要用：** `bc_sub_gdoc_grpo`（空转）、`bc_sub_gdoc_grpo_v2_full`（退步）。

---

## 动机

此前失败路径共同盲区：不奖励「这次 search 是否命中金标 doc」，或用 hop/entity 等易「人人有分」的过程项。  
Golddoc 线监督与 RL 主信号均为检索相关命中；v2_full 之后进一步发现：**整局 outcome + 全 token 广播** 无法教会「哪一步真正推进了任务」。

---

## Phase 1 — Gold-doc search-step BC

### 数据

```bash
python bc/build_golddoc_sub_sft.py --train-split-only
```

| 项 | 值 |
|----|-----|
| 输出 | `data/bc/sub_sft_golddoc_steps.jsonl` |
| 硬过滤 | 链必须命中 gold docid；window 内至少一步命中 |
| Step | 丢弃未命中 search 步；命中步 ×3 upsample |
| True hop | explore→entity→后步命中 gold（约 75%） |
| 规模 | **330** 链 → **3576** 行；**227** 题 |

### 训练

```bash
CUDA_VISIBLE_DEVICES=1 python -u bc/train_bc.py --config configs/bc_sub_golddoc.yaml
```

- 热启动：`checkpoints/bc_sub_multihop`
- 输出：`checkpoints/bc_sub_golddoc`
- 1500 steps，mean_loss≈1.13

### Holdout

| 设置 | Acc | mean gdoc |
|------|-----|-----------|
| 基线 `bc_main` + `bc_sub_multihop` | **12/166 = 7.2%** | （旧轨迹未记 gdoc） |
| **P1** `bc_sub_golddoc` | **12/166 = 7.2%** | **0.295** |

门控：acc ≥ 7.2% → 进入 Phase 2。

---

## Phase 2 — Online Sub-only GRPO（空转版，不可信）

配置：`configs/exp_online_sub_gdoc_grpo.yaml`

- `exp: sub_only`（冻 Main，只更 Sub）
- `R = 1.0·gdoc + 0.3·ans − λ·cost`；hop/entity/novel α = 0
- 曾报 holdout **16/166 = 9.6%**，但训练曲线 `approx_kl≈0`、`loss~1e-7` → **权重几乎没动**

### 空转原因与 v2 修复

| 问题 | 修复 |
|------|------|
| rollout 未存 `old_logprobs`，update 时现算 → ratio≈1 | `attach_behavior_logprobs` 在 GRPO 前写入 |
| outcome A 只在 last token + token-mean 稀释；`zero_()` view bug → `|A|=0` | 广播 A 到全 response（float clone） |
| 日志 kl 误导 | 增加 `approx_kl_post` |

---

## Phase 2b — Online GRPO v2 / v2_full（有学习信号，但任务退步）

配置：

- smoke：`configs/exp_online_sub_gdoc_grpo_v2.yaml`
- full：`configs/exp_online_sub_gdoc_grpo_v2_full.yaml`

| 项 | v2_full |
|----|---------|
| 热启动 | `bc_sub_golddoc` |
| epochs | 6（~22h） |
| tasks×group | 4×6 |
| grpo_passes | 2 |
| lr | 5e-5 |
| 截断 | `grpo_max_response_len=384`，`grpo_max_seq_len=768`（过紧） |
| 输出 | `checkpoints/bc_sub_gdoc_grpo_v2_full` |

Smoke 已验证：`frac_old=1`，`|A|≈0.8`，`kl_post>0`。

### v2_full 过程曲线（退步）

| epoch | train meanR | frac gdoc | frac ans | eval acc (n=32) | kl_post |
|------:|------------:|----------:|---------:|----------------:|--------:|
| 0 | 0.42 | 0.29 | 0.54 | 3.1% | 0.14 |
| 2 | 0.08 | 0.04 | 0.25 | 3.1% | 0.08 |
| 5 | 0.13 | 0.13 | 0.13 | 3.1% | 0.07 |

结论：**优化器在动，但 gdoc/ans 相对 ep0 下滑**——像在毁掉 BC 先验，而非学更好搜索。全量 166 holdout **未作为结论跑完**（主动中止）；不以空转 P2 的 9.6% 对比。

---

## 明确不做（已证实有害 / 无效）

- Offline query-style GRPO（2.4%）
- hop/entity 作主过程奖励（无组内排序、无学习）
- 信任空转 P2 holdout 数字
- 用 `bc_sub_gdoc_grpo_v2_full` 作推荐权重
- 为省显存把 GRPO response 砍到 384（多轮 search 进不了 loss）

---

## 下一步：Step-progress GRPO

整局 `gold_doc_hit` + 全 token 广播无法归因「哪次 search 推进了任务」。改为：

1. 每步 search 后算增量：`gold_doc_new` / `gold_ans_new` / `true_hop_advance`
2. `R = sum_t r_t + 0.3·ans − λ·cost`
3. Sub 记录 search token spans；正/负优势按 `r_t` 落到对应 span
4. 热启动仍 `bc_sub_golddoc`，更低 lr，更长 `grpo_max_response_len`（≥1024）

配置：`configs/exp_online_sub_stepprog_grpo.yaml`（smoke）/ `*_full.yaml`。

### Smoke（已完成，~3.7h）

```bash
CUDA_VISIBLE_DEVICES=1 python -u scripts/train_rl.py \
  --config configs/exp_online_sub_stepprog_grpo.yaml
```

| epoch | mean prog | frac gnew | \|A\| | kl_post | frac_old | frac_span |
|------:|----------:|----------:|------:|--------:|---------:|----------:|
| 0 | 1.26 | 0.50 | 0.057 | 0.022 | 1.0 | 1.0 |
| 1 | 0.71 | 0.25 | 0.354 | 0.022 | 1.0 | 1.0 |

- **学习信号门控通过**：`frac_old=1`，`kl_post>0`，`frac_span_localized=1`，日志有非零 `prog`/`gnew`；ep1 `|A|` 升高、loss 更负。
- **进度稳定性谨慎**：ep1 mean prog 相对 ep0 降至约 57%（触发 early_stop streak=1，未满 2 未熔断）。样本量小（4×4），噪声大；**暂不自动开 full**，需更大 `tasks_per_step` 再确认 prog 不持续腰斩。
- ckpt：`checkpoints/bc_sub_stepprog_grpo`；日志：`outputs/train_online_sub_stepprog_grpo.log`
