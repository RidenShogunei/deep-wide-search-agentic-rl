# Gold-doc Search-step BC → Online Sub GRPO → 交替解冻 Main

> 日期：2026-08-07 ~ 2026-08-17  
> 状态：**系列实验收束**。官方对齐无显著可部署提升；瓶颈在检索证据链。总表见 [`EXPERIMENT_SUMMARY.md`](EXPERIMENT_SUMMARY.md)。  
> 失败实验代码见分支 `archive/failed-experiments`（不在 `main`）。

## 结果总表

| 方法 | Holdout / 过程 | 结论 |
|------|----------------|------|
| `bc_main` + `bc_sub_multihop` | **12/166 = 7.2%** | **当前可用基线** |
| Golddoc BC `bc_sub_golddoc` | 12/166 = 7.2%，mean gdoc≈0.295 | 门控过；作 RL 热启动 |
| Filtered multihop BC | ~6.0% | 差于基线 |
| Offline Sub GRPO v2 | 4/166 = 2.4% | 有害 |
| Online gdoc GRPO（空转 P2） | 曾报 16/166=9.6%，gdoc≈0.331 | **更新无效**（无 `old_logprobs` / A 广播 bug）；数字不可信 |
| Online gdoc GRPO **v2_full** | 小 eval 0–3%；train gdoc/ans **下滑** | 有真实 KL/`|A|`，但毁 BC 先验；**不推荐** |
| Alternating + hop/entity 过程奖 | 无学习（loss~1e-7） | 不采用（过程项人人有分） |
| **Stepprog Sub-only full** | **11/166 = 6.6%**；gdoc≈0.277；prog≈0.606 | 有学习信号，**acc/gdoc 未超 BC**；**不推荐作权重** |
| **Gated alternating full** | **13/166 = 7.8%**；gdoc≈0.307；prog≈0.632 | 略超 7.2% 基线（+1 题）；小增益 |
| **Main-only 固定证据纯 EM full** | 固定证据 eval 峰值 **27/32=84.4%** | **Main 在完整证据下可学 EM**；≠ 全链路 holdout |
| **snip2048 接口（协议外）** | **17/166 = 10.2%** | 最大涨幅；非官方对齐 |
| SPAWN-DPO / Sub query-DPO | 7.2% / snip2048 上退步 | 未打通 snip→EM |

**推荐 adapters（生产/对比锚点）：** `checkpoints/bc_main` + **`bc_sub_multihop` 或 `bc_sub_golddoc`**。  
候选可试：`rl_main_alt_gated_full` + `rl_sub_alt_gated_full`（holdout 13/166，略高但幅度小）。  
**不要用：** 归档分支上的 gdoc/stepprog/offline/query-DPO 及 **`rl_*_alt_gated_full_long`（4.2%）**。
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

## Phase 3 — Step-progress GRPO（Sub-only）

整局 `gold_doc_hit` + 全 token 广播无法归因「哪次 search 推进了任务」。实现为：

1. 每步 search 后算增量：`gold_doc_new` / `gold_ans_new` / `true_hop_advance`
2. `R = sum_t r_t + 0.3·ans − λ·cost`
3. Sub 记录 search token spans；正/负优势按 `r_t` 落到对应 span
4. 热启动 `bc_sub_golddoc`，lr=`1e-5`，`grpo_max_response_len≥1024`；`exp: sub_only`（Main 冻结）

配置：`configs/exp_online_sub_stepprog_grpo.yaml`（smoke）/ `*_full.yaml`。  
多卡 rollout：`rl/parallel_rollout.py`（GPU 0–3 采轨迹，GPU 4 做 GRPO）。

### 3.1 Smoke / Full 训练

| | Smoke | Full |
|--|-------|------|
| 时长 | ~3.7h | ~11.4h |
| 学习信号 | `frac_old=1`，`kl_post>0`，`frac_span=1` | 同左；非空转 |
| train prog | ep0≈1.26 → ep1≈0.71 | 0.46–0.96 振荡，未像 v2 崩塌 |
| train frac_ans | — | ep0≈0.27 → ep3≈0.15（prog 冲高时 ans 掉） |
| 小 eval n=32 | — | ~3%（噪声大） |
| ckpt | — | `checkpoints/bc_sub_stepprog_grpo_full`（+ `_best`） |

### 3.2 Holdout 166

配置：`configs/eval_stepprog_full_holdout.yaml`（4 shard）。  
产物：`outputs/eval_stepprog_full_holdout_summary.json` / `*_gate.json`。

| | Acc | mean gdoc | mean episode_progress |
|--|----:|----------:|----------------------:|
| multihop / golddoc BC | **12/166 = 7.2%** | ~0.295（P1） | — |
| **stepprog full** | **11/166 = 6.6%** | **0.277** | **0.606** |

与 BC 题级对照（同 166）：vs golddoc 共对 9、独对 2/3；vs multihop 独对 4/5 → **同一批题小幅翻转，非系统性超过 BC**。

Holdout 拆开（轨迹 meta）：

| | correct (11) | wrong (155) |
|--|-------------:|------------:|
| mean gdoc | **1.00** | 0.23 |
| mean prog | **2.87** | 0.45 |
| gdoc≥0.5 仍错 | — | **35** |
| prog≥1 仍错 | — | **35** |

例（有金标文档仍答错）：`Education` vs `Swahili poetry`；`2019` vs `2010`；错人名/错引用句。

### 3.3 根因（为何过程有信号、acc 不涨）

**结论：优化器在优化 R，但 R 与 holdout Exact Match 对齐弱；瓶颈在 Main 作答，Sub-only 推不动。**

1. **奖励–任务脱节（主因）**  
   `r_t` 奖励新金标 doc / 答案串出现 / hop，**不直接奖励最终 EM**。  
   Holdout prog≈0.61、acc 仅 6.6% → 典型 proxy 成功、outcome 不动。  
   Main 全程冻结：Sub 再会搜，决策层（SPAWN/ANSWER、读 report）不变。

2. **Progress 可被弱命中刷高**  
   snippet 里出现答案串 ≠ 能推出最终答案；新金标 docid ≠ Main 会用、≠ 证据够用。  
   组优势仍来自整局 `R`；span 只改「A 贴在哪」，不改「什么叫好」。

3. **相对 BC 略伤检索先验、没补回来**  
   gdoc 0.277 < P1 的 0.295；acc 12→11。  
   不同于 v2_full 腰斩式毁先验：stepprog **没崩**，也 **没超过** 热启动。

4. **小样本噪声**  
   n=166 上 −1 题在二项噪声边缘，但方向与 gdoc 略降一致，不宜解读成「差点就好」。

因果链：

```text
步级 gdoc/ans 过程奖 ↑
  → Sub 更会堆检索过程分（train prog 可冲高）
  → 部分题金标进上下文，Main 仍答错（35 题 gdoc&wrong）
  → ans 权重仅 0.3 且 Main 不更新
  → holdout acc ≈ 基线（11 vs 12）
```

---

## Phase 4（提案）— 门控交替：适当时机解冻 Main

与用户结论一致：**可以、且应该交替训练；但不要一上来双开，要在过程侧稳定后再解冻 Main。**

仓库已有 `exp: alternating`（`rl/alternating_trainer.py`）：每 epoch 冻 Main 更 Sub → 冻 Sub 更 Main。  
历史坑：`EXP_ALTERNATING_MULTIHOP_LONG.md` 用 hop/entity 等「人人有分」过程项 → **无有效更新**。  
本提案与旧交替的差异：Sub 侧继续用 **可区分的 step-progress / gdoc**；Main 侧奖励 **以答案为主**，避免再给 Main 喂稠密检索 shaping。

### 4.1 为什么必须解冻 Main

- 答对题 **全部** gdoc=1，但 **大量 gdoc=1 仍错** → 检索必要、作答/调度才是边际瓶颈。  
- Sub-only 已证明：过程奖涨 ≠ EM 涨。  
- Main 负责 SPAWN 目标、何时 ANSWER、如何读 Sub report —— 这些 token 从未被 GRPO 更新。

### 4.2 建议日程（门控，而不是固定「每 epoch 都双更」）

| 阶段 | 模式 | 目标 | 进入下一阶段门控 |
|------|------|------|------------------|
| **A** | `sub_only`（可短跑） | 保持/略升 gdoc；`kl_post>0`；**不崩 BC** | 小 eval 或 64–166：gdoc ≥ BC−ε，acc ≥ 基线−1 题 |
| **B** | `alternating`，**Main 侧 ans 权重大** | 专吃「有证据仍答错」 | train frac_ans 或 holdout acc 相对 A 有增益 |
| **C**（可选） | 降低 Sub 过程 α / 提高 ans | 防 Sub 继续刷 proxy | 监控 gdoc 不掉、acc 升 |

热启动建议：**`bc_main` + `bc_sub_golddoc`（或 multihop）**，**不要**用 stepprog full 作 Sub 初值（略伤先验）。  
若要用 stepprog 的实现资产：只复用 **span 定位 + step_progress 算子**，权重从 BC 重开。

### 4.3 奖励不对称（关键）

| 角色 | 建议 R | 说明 |
|------|--------|------|
| **Sub** | `sum r_t`（弱）+ **更高** `α_ans`（如 0.5–1.0）− cost；或 `r_t` 仅在「本局最终答对」时放大 | 减少「搜到就算赢」 |
| **Main** | **`1.0·ans − λ·cost`**（可加极弱 gdoc 门控：无 gdoc 则 ans 项打折） | 学「何时答 / 答什么 / 派什么 goal」 |

可选门控项（实现简单、对齐强）：

- `R_main = ans`；仅当 `gold_doc_hit` 时给满 ans，否则 ans×β（β≪1）——逼 Main 在证据不足时少乱 ANSWER。  
- 或 outcome：`R = ans`，过程项只进 Sub 的 span 优势、不进 Main。

### 4.4 风险与护栏

| 风险 | 护栏 |
|------|------|
| Main 乱答刷短 episode | cost / 强制先 SPAWN 的 protocol；或 ans 需 gdoc 门控 |
| 双方同时漂、毁 BC | 低 lr（≤1e-5）；每 1–2 epoch 对照 holdout；保留 BC ckpt |
| 旧交替「无学习」再现 | 禁止 hop/entity 作主过程项；验收看 `\|A\|`、`kl_post`、`frac_ans` |
| 训练墙钟翻倍 | Main 步可减 `tasks_per_step` / `group_size`；先 smoke 1–2 epoch |

### 4.5 验收口径

- **主指标**：holdout 166 Exact Match（须 **> 12/166** 才算超过基线）。  
- **辅指标**：mean gdoc 不显著低于 0.29；「gdoc&wrong」占比下降（Main 吃掉证据）。  
- **负向**：acc≤11 或 gdoc 持续下滑 → 停，回退 BC。

### 4.6 实现入口（已落地）

| 项 | 路径 |
|----|------|
| 角色 reward | `rl/reward.py`：`resolve_reward_kwargs`、`ans_scale_without_gold_doc` |
| 调度 | `AlternatingTrainer`：`reward_profile=sub\|main`；`sub_only_epochs` 先暖 Sub |
| 并行 | `parallel_rollout` 同步 **Main+Sub** adapter；按 profile 算 R |
| Smoke | `configs/exp_alternating_gated_smoke.yaml`（2 ep，Main 从 ep0 解冻） |
| Full | `configs/exp_alternating_gated_full.yaml`（6 ep，`sub_only_epochs=1`）；**长窗重跑** `*_full_long.yaml`（seq=3072 / resp=1536） |

```bash
# smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4 python -u scripts/train_rl.py \
  --config configs/exp_alternating_gated_smoke.yaml \
  2>&1 | tee outputs/train_alt_gated_smoke.log
```

Smoke 门控：`[sub]`/`[main]` 均 `|A|>0`、`kl_post>0`、`frac_old=1`；train `frac_ans` 相对 ep0 不崩 → 再开 full。  
**2026-08-12 smoke 已过**（~2.2h，`ALTERNATING_RL_OK`）；**full 已完成** holdout **13/166=7.8%**。  
**长度**：当前 full_long 为 `grpo_max_seq_len=8192`，`grpo_max_response_len=4096`（2048 时仍 `trunc_resp≈0.24`）。GRPO 日志含 `trunc_seq`/`trunc_resp`。
交叉：`docs/EXP_ALTERNATING_MULTIHOP_LONG.md`（反面教材）。

---

## Phase 5 — Main-only 固定证据纯 EM（诊断）

**动机**：full_long 在长窗下强化了过程奖 hacking，holdout 掉到 4.2%；stepprog 也显示大量 **gdoc=1 仍答错**。需要隔离检验：**在证据已充分且 Sub 冻结时，Main 是否存在可学习的 Exact Match 信号。**

### 设计

| 项 | 设定 |
|----|------|
| 窗口 | **保持** `grpo_max_seq_len=8192` / `grpo_max_response_len=4096` |
| Sub | **冻结**（不更新、不重搜） |
| Report | 金标 doc 构造的固定报告（优先含答案片段）；`data/bc/fixed_main_reports.jsonl` |
| Rollout | 每题注入固定 `reports` → **仅 ANSWER 一步**；同题采样 `group_size` 条 |
| Reward | **纯 EM**（`alpha_answer=1`，其余 α=0，`lambda_cost=0`） |
| 热启动 | `checkpoints/bc_main`（Sub adapter 仅占位） |

### 入口

```bash
# 构建固定 report（默认要求答案出现在 evidence）
python rl/build_fixed_main_reports.py --require-answer-in-evidence

# smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4 python -u scripts/train_rl.py \
  --config configs/exp_main_only_em_smoke.yaml \
  2>&1 | tee outputs/train_main_only_em_smoke.log

# full（smoke 过后再开）
CUDA_VISIBLE_DEVICES=0,1,2,3,4 python -u scripts/train_rl.py \
  --config configs/exp_main_only_em_full.yaml \
  2>&1 | tee outputs/train_main_only_em_full.log
```

| 项 | 路径 |
|----|------|
| 模式 | `exp: main_only`（`AlternatingTrainer` + `train_rl.py`） |
| Wrapper | `task["fixed_reports"]` → 跳过 Sub，ANSWER-only |
| Smoke / Full | `configs/exp_main_only_em_smoke.yaml` / `*_full.yaml` |

### 验收

- **学习信号**：`[main]` `|A|>0`、`kl_post>0`、`frac_old≈1`；`trunc_resp` 可接受（ANSWER 通常短）。  
- **能力**：固定证据 eval 的 `answer_accuracy` 相对 ep0 **明显上升** → 说明 Main 在完整证据下可学 EM。  
- **若无学习 / acc 不涨**：瓶颈更可能在表示/对齐，而非「缺 Sub 证据」；不宜再堆检索 shaping 指望抬 holdout。  
- 本实验 **不直接替代** 全链路 holdout 对比；全链路仍以 BC 7.2% / gated short 7.8% 为锚。

Smoke 门控（2026-08-14）：ep0 `[main]` `|A|=0.15`、`kl_post>0`、`frac_old=1`、`trunc=0`；固定证据 eval≈0.8（n 小）。~10min。  
**Full 已完成**（~56min）：固定证据 eval（n=32）ep0 **75%** → 峰值 ep3 **84.4%** → ep5 **78.1%**；best=`checkpoints/rl_main_only_em_full_best`。  
**结论**：在冻结 Sub + 充分证据下，Main **具备可学习的 EM 信号**（峰值相对 ep0 +3 题）；波动说明 batch 方差仍大，但诊断目标已达成。

### 配对评测（已完成，2026-08-14）

| Arm | 结果 | 含义 |
|-----|------|------|
| fixed_em | **92/110 = 83.6%** | 金标证据下 Main-best 能答 |
| fixed_bc | **91/110 = 82.7%** | BC Main 几乎同样强 |
| live_em | **12/166 = 7.2%**（gdoc≈0.307） | Main-best + 冻结 Sub 全链路 = BC |
| live_bc | **12/166 = 7.2%** | 对照 |
| **replay_em** | **12/166 = 7.2%**（overlap 110 上同为 12/110） | live Sub report 回灌 ANSWER-only |

同题 overlap（110）：`fixed_ok_live_fail=80`，`replay_ok_live_fail=0`（replay≡live）。  
**判定：`fixed ≫ replay ≈ live` → 性能损失主因是 Sub report 质量（及检索到可答证据），不是 SPAWN/ANSWER 调度本身。** Main-only EM 权重接回全链路**无增益**（与 BC 打平），符合「瓶颈在证据」而非「Main 不会读充分证据」。

产出：`outputs/paired_main_eval_summary.json`；分析脚本 `scripts/analyze_paired_main_eval.py`。

---

## Phase 6 — Oracle 子目标漏失诊断（已完成，2026-08-14）

冻结 Main；live_em **154 失败题**：offline 解析 live SPAWN 路径 + 金标 title oracle 子目标 → `bc_sub_golddoc` live 检索/report。

### 最终对照（n=154）

| first_loss_stage | live SPAWN | oracle 子目标 |
|------------------|------------|---------------|
| **lost_at_retrieval** | **136 (88%)** | **70 (45%)** |
| lost_at_report | 16 (10%) | 24 (16%) |
| retained（含 goal_leak） | 2 (1%) | **60 (39%)** |

| 辅指标 | live | oracle |
|--------|------|--------|
| snippets 含答案 | 11.7% | **54.5%** |
| report 含答案 | 1.9% | **39.0%** |
| gold_doc_hit | 25.3% | **84.4%** |

### 分流结论

1. **SPAWN 子目标质量很关键**：换 oracle 后 gdoc 25%→84%，report 含答案 2%→39%；约四成失败题可被「更好的子目标」救到 report 层。  
2. **即使用 oracle，仍有 ~45% 卡在检索**（snippet 无答案）→ 需训 **Sub 检索/query**。  
3. **~16% 卡在 report**（有 snippet 但 report 丢掉答案）→ 次要训 **Sub report 生成**。  
4. 与 Phase 5 一致：全链路瓶颈在「证据链」，不是 Main EM；下一步优先 **Main 冻结下的 Sub 检索**，辅以 report，并考虑改善 SPAWN（或 oracle-style 目标监督）。

```bash
bash scripts/run_diag_oracle_subgoal.sh
# 产出：outputs/diag_oracle_subgoal.jsonl / *_summary.json
```

---

## Phase 7 — SPAWN 偏好训练 + 检索接口消融（进行中）

### 7.1 Main SPAWN preference（冻结 ANSWER / 冻结 Sub）

对每道 **train** 题：Main 采样 K 个 SPAWN → 冻结 `bc_sub_golddoc` 执行 → 以  
`answer_in_snippets` / `answer_in_report` / `gold_doc_hit` 打分，构造 chosen/rejected。

| 项 | 路径 |
|----|------|
| 指标 | `rl/spawn_pref_metrics.py` |
| 构数 | `scripts/build_main_spawn_pref.py` / `scripts/run_build_main_spawn_pref.sh` |
| 数据 | `data/bc/main_spawn_pref.jsonl` |
| 训练 | `bc/train_main_spawn_dpo.py` + `configs/bc_main_spawn_dpo.yaml`（轻量 DPO，不依赖 TRL） |

```bash
# smoke
LIMIT=8 GROUP_SIZE=4 bash scripts/run_build_main_spawn_pref.sh
# full
bash scripts/run_build_main_spawn_pref.sh
CUDA_VISIBLE_DEVICES=0 python bc/train_main_spawn_dpo.py --config configs/bc_main_spawn_dpo.yaml
```

验收：偏好对数量；chosen 的 snip/report 命中率显著高于 rejected；SPAWN-DPO Main + 冻结 Sub holdout 相对 BC 的 gdoc / report-含答案 上升。

**构数已完成（2026-08-16）：** train 664 题 → **239** 对偏好（`data/bc/main_spawn_pref.jsonl`）；chosen 含 snip≈49%、report≈31%。  
**DPO 已完成：** `checkpoints/bc_main_spawn_dpo`（1 ep / 239 steps）。  
**Holdout：** `bc_main_spawn_dpo` + 冻结 Sub = **12/166 = 7.2%**（gdoc≈0.313），与 BC 打平（gain/lose 各 1）；**未抬 EM**。SPAWN 偏好 alone 不够，需继续 Sub 检索/接口侧。

### 7.2 `gdoc=1 & snippet 无答案` 消融（已完成）

```bash
python scripts/ablate_gdoc_passage.py --fetch-missing
# → outputs/ablate_gdoc_passage_summary.json
```

| path | n | full_doc 含答案 | 接口截断 | 答案不在/不匹配 | snip1024 | snip2048 |
|------|---|-----------------|----------|-----------------|----------|----------|
| oracle | 48 | **43.8%** | 21 | 27 | 20.8% | 27.1% |
| live | 24 | **29.2%** | 7 | 17 | 8.3% | 16.7% |

**解读（混合）：**
- ~30–44% 属 **接口截断**（全文有答案，512-token snippet 没有）→ 值得试 `snippet_max_tokens↑` / `get_document`
- 多数仍是 **检索到的 gold doc 全文也检不出答案串**（或 EM 字符串过严）→ 仍需训 **Sub 查询/选文**
- 加大 snippet 只能部分挽回（oracle 2048 仍仅 27%）

随后再分两路训 Sub：未命中文档（检索）vs report 信息遗漏（报告生成）。

---

## Phase 8 — Live 检索接口消融 → Sub query 偏好（进行中）

**约束：** 冻结 `bc_main` + `bc_sub_golddoc`；只改检索接口 / 随后只训 Sub query。

### 8.1 Live 接口消融（优先）

| 臂 | 配置 | 含义 |
|----|------|------|
| baseline | `eval_golddoc_holdout` | snip=512，无 get_document |
| snip2048 | `configs/eval_iface_snip2048_holdout.yaml` | search snippet→2048 |
| autodoc | `configs/eval_iface_autodoc_holdout.yaml` | search 后自动 append top-5 **query-window** passage（2048 tok；确定性 get_document） |
| getdoc | `configs/eval_iface_getdoc_holdout.yaml` | 工具+提示启用 `get_document`（模型自选调用） |

```bash
bash scripts/run_iface_ablation_holdout.sh
# → outputs/iface_ablation_summary.json
python scripts/analyze_iface_eval.py \
  --baseline outputs/eval_golddoc_holdout.jsonl \
  --arms outputs/eval_iface_snip2048_holdout.jsonl \
         outputs/eval_iface_autodoc_holdout.jsonl \
         outputs/eval_iface_getdoc_holdout.jsonl
```

**验收：** 相对 baseline 的 `frac_answer_in_snippets` / holdout EM。  
- 若 snip/EM 明显上升 → 接口是瓶颈，可固化 autodoc/snip2048 再训。  
- 若答案文本仍大多检不出 → 进入 8.2。

实现要点：`BrowseCompPlusTools.auto_append_documents` + `passage_window=query|head`；Sub prompt 在 `include_get_document` 时切换。

**Holdout 结果（已完成）：**

| 臂 | EM | snip | report | gdoc | vs BC |
|----|-----|------|--------|------|-------|
| baseline snip512 | 12/166=7.2% | 19.3% | 8.4% | 29.5% | — |
| **snip2048** | **17/166=10.2%** | 22.9% | 11.4% | 31.3% | **+5/−0** |
| autodoc | 16/166=9.6% | 23.5% | 11.4% | 33.1% | +4/−0 |
| getdoc | 14/166=8.4% | 17.5% | 9.6% | 31.3% | +5/−3 |

**固化：`snippet_max_tokens=2048`。** 随后 8.2 训 Sub query。

### 8.2 Sub query 偏好（`snippet_contains_answer`）

**设定：** 固定 `snippet_max_tokens=2048`；冻结 `bc_main` 与既有 report 流程；同 SPAWN 子目标采样多条 **first-search query**；以返回 snippet 是否含答案构造偏好；DPO **只优化 search-query assistant 段**；验收 snip→report→EM 传递。

| 项 | 路径 |
|----|------|
| 构数 | `scripts/build_sub_query_pref.py`（first tool_call only） |
| 训练 | `bc/train_sub_query_dpo.py` + `configs/bc_sub_query_dpo.yaml` |
| 权重 | `checkpoints/bc_sub_query_dpo` |
| Holdout | `configs/eval_sub_query_dpo_holdout.yaml`（snip2048） |
| 对比基线 | `outputs/eval_iface_snip2048_holdout.jsonl`（17/166） |
| 传递分析 | `outputs/sub_query_dpo_transfer_summary.json` |

```bash
# 全流程（4 卡构数 → 训 → holdout）
bash scripts/run_sub_query_dpo_pipeline.sh
# smoke
LIMIT=8 GROUP_SIZE=4 N_SHARDS=2 bash scripts/run_sub_query_dpo_pipeline.sh
```

**门控：** 相对 snip2048 基线，`frac_answer_in_snippets` 上升且 report/EM 同向或至少不掉。

**Holdout（已完成，负面）：** 113 对 → DPO → snip2048 上 **13/166=7.8%**（基线 17/166）；snip +0.6pp，report↓，EM −4（+1/−5）。**不采用 `bc_sub_query_dpo`。**

### 8.3 官方 Qwen3-32B LLM judge（本地）

训练/既往 holdout 用的是 **Exact Match**，不是官方主榜 judge。本地复评：

```bash
# 下载（ModelScope；HF 常超时）→ /home/jinxu/models/modelscope
# 冒烟
LIMIT=8 TP=4 bash scripts/run_rejudge_holdout_qwen32b.sh
# 全量 golddoc holdout
INPUT=outputs/eval_golddoc_holdout.jsonl bash scripts/run_rejudge_holdout_qwen32b.sh
```

脚本：`scripts/rejudge_holdout_qwen32b.py`（官方 GRADER_TEMPLATE + vLLM）。

---

## 明确不做（更新）

- Offline query-style GRPO（2.4%）
- hop/entity 作主过程奖励（无组内排序、无学习）
- 信任空转 P2 holdout 数字
- 用 `bc_sub_gdoc_grpo_v2_full` / `bc_sub_stepprog_grpo_full` 作推荐权重
- 为省显存把 GRPO response 砍到 384（多轮 search 进不了 loss）
- **在 Main 仍冻着时，指望再堆检索 shaping 拉高 holdout EM**
- **把 gated full_long（4.2%）当推荐权重**
- **SPAWN-DPO alone 当生产权重**（未抬 EM）