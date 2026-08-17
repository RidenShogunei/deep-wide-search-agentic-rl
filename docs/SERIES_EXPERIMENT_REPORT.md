# BrowseComp-Plus DualLoRA 系列实验报告（详版）

> **时间跨度：** 2026-07 下旬 → 2026-08-17  
> **模型：** Qwen3.5-9B + Main/Sub DualLoRA（r=8, α=16）  
> **数据划分：** train 664 / holdout **166**（`data/bc/split_ids.json`）  
> **默认判分：** Exact Match（字符串级）；官方主榜另用 **Qwen3-32B** LLM judge  
> **官方对齐检索：** BM25 top-5、`snippet_max_tokens=512`、无 `get_document`  
> **硬件：** 7×A100 40GB；训练环境 conda `Multi_ScienceWorld`；32B judge 用独立环境 `qwen32b_judge`  
> **失败代码归档：** 分支 `archive/failed-experiments`（不在 `main`）

分阶段原始笔记：`EXP_SUB_GOLDDOC_SEARCH.md`、`EXP_ALTERNATING_MULTIHOP_LONG.md`、`EXP_SUB_OFFLINE_GRPO.md`、`EXP_FILTERED_MULTIHOP_SUB_SFT.md`、`ARCHITECTURE_AND_EXPERIMENTS.md`。  
精简总表：`EXPERIMENT_SUMMARY.md`。

---

## 0. 问题陈述与最终结论

### 0.1 要解决什么

双智能体协议：Main 负责 SPAWN / ANSWER，Sub 负责 search 并写结构化 report。  
早期 BC SFT 后 holdout Exact Match 约 **7%**。核心问题是：

> **涨分该改 Main、改 Sub、改调度奖励，还是改检索接口 / 证据质量？**

做法是「先定位瓶颈 → 针对性改一处 → 用 holdout / 中间量验收 → 证伪就停」，而不是盲目堆 GRPO。

### 0.2 一句话结论

**全链路瓶颈是「活检索经常拿不到（或 512 截断后看不到）含答案的证据」**，不是 Main 的 EM 技能，也不是单纯 SPAWN/ANSWER 调度。

- **官方对齐生产锚点：** `bc_main` + `bc_sub_golddoc` / `bc_sub_multihop` → **12/166 = 7.2%**  
- **官方对齐下无稳定、可部署的显著 EM 提升**（gated short 仅 +1 题到 7.8%）  
- **协议外** snip2048 → **17/166 = 10.2%**（最大涨幅，不能当主榜）  
- **本地 32B 复评** golddoc 轨迹：LLM judge 与 EM **同为 12/166**（不是「EM 太严」假象）

---

## 1. 时间线总览

| 大约日期 | 阶段 | 改了什么 | Holdout / 关键结果 |
|----------|------|----------|-------------------|
| 07-29 ~ 07-30 | BC SFT 奠基 | Main/Sub LoRA 监督微调 | 后定为 **12/166** 基线 |
| 08-03 ~ 08-04 | 交替 GRPO + hop/entity 过程奖 | 稠密过程 α；microbatch OOM 修复 | **无学习**（loss~1e-7）；小 eval=0 |
| 08-04 | Filtered multihop Sub SFT | teacher 轨迹过滤 BC | ~**6.0%**，差于基线 |
| 08-05 | Offline Sub GRPO | 离线组内强/弱对比 | **4/166 = 2.4%** |
| 08-07 ~ | Golddoc search-step BC | 只监督命中金标的 search 步 | **12/166**，gdoc≈0.295 |
| 08-08 ~ | Online gdoc GRPO（空转→v2） | 修 old_logprobs / A 广播 | 空转虚高 9.6%；v2_full **毁先验** |
| 08-10 ~ | Step-progress GRPO | 步级过程奖 + span 优势 | **11/166**；有学习、EM 不涨 |
| 08-12 ~ | Gated alternating | 解冻 Main；ans 权重大 | short **13/166**；long **7/166** |
| 08-14 | Main-only 固定证据 + 配对评测 | 纯 EM；fixed/live/replay | 固定 ≈84%；live=replay=7.2% |
| 08-14 | Oracle SPAWN 诊断 | 金标 title 子目标 | gdoc 25%→84%；仍 45% 卡检索 |
| 08-15 ~ | Passage / 接口消融 | snip↑、autodoc、getdoc | snip2048 **17/166** |
| 08-16 | SPAWN-DPO / query-DPO | 偏好学习 | SPAWN 打平；query-DPO **13/166**（相对 17 退） |
| 08-17 | 冻结检索换 BC report | 消融负迁移 vs 证据 | BC report **3/166**；原 DPO report 14/166 |
| 08-17 | Qwen3-32B rejudge | 官方模板本地复评 | 与 EM **一致 12/166** |

---

## 2. 阶段详述（按时间顺序）

### 2.1 BC SFT 奠基（约 2026-07-29 ~ 07-30）

**改动：** 从 BrowseComp-Plus 官方 run 重构 Main/Sub 监督数据，训练 DualLoRA。

**Sub 训练演进**

| 版本 | Checkpoint | 关键改动 | Steps | mean_loss |
|------|------------|----------|-------|-----------|
| v1 | `bc_sub_v1_fullseq_*` | `max_length=1024`，全序列 loss | 1400 | 0.638 |
| v2 | 后为 `bc_sub` / multihop 线 | `max_length=1536`，assistant_only，expand turns，thinking off，左截断 | 3200 | **0.032** |

**Main 训练演进**

| 版本 | Checkpoint | 关键改动 | Steps | mean_loss |
|------|------------|----------|-------|-----------|
| 短上下文 | `bc_main_len1024_*` | `max_length=1024`（ANSWER 观测大量被截断） | 540 | 0.678 |
| 长上下文 | **`bc_main`** | `max_length=3072`（约覆盖 93% answer demo） | 1200 | **0.297** |

**为何重要：** Main 必须拉长上下文，否则 ANSWER 演示学不全。Sub v2 的 loss mask / 长度是后续所有 RL 热启动基础。

**Holdout 锚点（后续对照基准）：**  
`bc_main` + `bc_sub_multihop` → **12/166 = 7.2%**（官方对齐 snip512）。

早期协议 smoke 只验证 SPAWN→search→ANSWER 通路，不作为能力结论。  
早期 alternating smoke（未加载 BC adapter）仅验证 GRPO 通路。

---

### 2.2 交替 GRPO + hop/entity 过程奖励长跑（2026-08-03 ~ 08-04）

**动机：** 失败分析认为瓶颈是「不会多跳」（constraint-stacking，而不是 entity→再搜）。想用过程项强化多跳。

**改动（奖励形状）：**

\[
R = \mathrm{ans}
  + 0.40\cdot\mathrm{gdoc}
  + 0.15\cdot\mathrm{entity}
  + 0.15\cdot\mathrm{hop}
  + 0.15\cdot\mathrm{ret}
  + 0.10\cdot\mathrm{novel}
  - 0.05\cdot\mathrm{cost}
\]

- 模式：`alternating`（每 epoch 冻 Main 更 Sub → 冻 Sub 更 Main）  
- 热启动：`bc_main` + `bc_sub_multihop`  
- 计划 12 epoch；`tasks_per_step=6`，`group_size=4`，`eval_n=8`

**工程改动：** 首跑 Sub GRPO `log_softmax` **CUDA OOM** → `rl/grpo_verl.py` 改为 **microbatch=1** + `empty_cache`；配置 `grpo_max_seq_len=768`，`grpo_max_response_len=384`。

**结果（完成 epoch 0–3，~14.5h 后手动停）：**

| epoch | train ans | train gdoc | train hop | train R | eval acc (n=8) | GRPO loss |
|------:|----------:|-----------:|----------:|--------:|---------------:|-----------|
| 0 | 0.375 | 0.250 | 0.750 | 0.680 | **0** | ~1e-7 |
| 1 | 0.125 | 0.333 | 0.458 | 0.397 | **0** | ~1e-7 |
| 2 | 0.167 | 0.229 | 0.667 | 0.440 | **0** | ~1e-8 |
| 3 | 0.104 | 0.229 | 0.688 | 0.386 | **0** | ~1e-8 |

**发现：**

1. hop 很高（0.46–0.75）但 **eval acc 恒为 0** → 过程行为与答题脱节。  
2. loss ~1e-7 → **几乎无有效策略更新**。  
3. 根因：hop/entity/novel 等「多数轨迹人人有分」→ 组内排序不变 → GRPO 学不到。  

**结论：** 过程奖必须**可区分同题不同 rollout**；禁止再把 hop/entity 当主过程项。详见 `EXP_ALTERNATING_MULTIHOP_LONG.md`。

---

### 2.3 Filtered Multihop Sub SFT（2026-08-04）

**动机：** 在线过程奖学不动，改从 teacher（gpt5/o3）做 **reward-filtered BC**：只留有 hop + 有用检索的链。

**改动：**

- 数据：`bc/build_filtered_multihop_sub_sft.py`  
- 过滤：train-only；require hop；`gold_doc_hit ∨ retrieval_hit`；gold 链 ×2 upsample  
- 规模：**533** unique → **1055** 行；**375** 题；frac_gdoc≈**0.98**  
- 训练：单卡；`max_length=1536`，`max_steps=1500`

**结果：** Holdout ~**6.0%**，**差于** 7.2% 基线。

**结论：** 过滤 teacher BC 不能自动抬 EM；后续转向「直接奖励金标 doc 命中」的 golddoc 线。

---

### 2.4 Offline Sub GRPO（2026-08-05）

**动机：** veRL 0.8 无 offline DPO；用离线 teacher 轨迹做组内强/弱 GRPO（只更 Sub）。

**数据：** `build_offline_sub_buffer.py` → **2034** episodes / **624** groups；组内 reward std≈**0.374**；strong=hop query，weak=first constraint query。

**改动 v1→v2：**

| 问题 | 修复 |
|------|------|
| update 时用当前权重重算 `old_logprobs` → ratio≡1 | epoch 初冻结 π_old 写入 episode |
| 日志看不清是否在学 | 增加 `|A|` / `approx_kl` / `grad_norm` |

**结果：** v2 holdout **4/166 = 2.4%**（远低于 7.2%）。

**结论：** 离线 query-style GRPO **有害**；禁止采用。详见 `EXP_SUB_OFFLINE_GRPO.md`。

---

### 2.5 Gold-doc search-step BC（Phase 1，约 2026-08-07）

**动机：** 此前共同盲区——不奖励「这次 search 是否命中金标 doc」。

**改动（数据）：**

| 项 | 值 |
|----|-----|
| 脚本 | `bc/build_golddoc_sub_sft.py --train-split-only` |
| 硬过滤 | 链必须命中 gold docid；window 内至少一步命中 |
| Step | 丢弃未命中 search；命中步 ×3 upsample |
| True hop | explore→entity→后步命中 gold（约 **75%**） |
| 规模 | **330** 链 → **3576** 行；**227** 题 |

**训练：** 热启动 `bc_sub_multihop` → `bc_sub_golddoc`；1500 steps；mean_loss≈**1.13**。

**Holdout：**

| 设置 | Acc | mean gdoc |
|------|-----|-----------|
| `bc_main` + `bc_sub_multihop` | **12/166 = 7.2%** | — |
| `bc_main` + **`bc_sub_golddoc`** | **12/166 = 7.2%** | **0.295** |

**门控：** acc ≥ 7.2% → 进入 online GRPO。`bc_sub_golddoc` 成为后续 RL 默认热启动。

---

### 2.6 Online Sub-only gdoc GRPO（Phase 2 / 2b）

#### 2.6.1 空转版（数字不可信）

**改动：** `exp: sub_only`；`R = 1.0·gdoc + 0.3·ans − λ·cost`；hop/entity/novel α=0。

**曾报：** holdout **16/166 = 9.6%**，gdoc≈0.331。  
**但：** `approx_kl≈0`、`loss~1e-7` → **权重几乎没动**。

**根因与修复：**

| Bug | 修复 |
|-----|------|
| rollout 未存 `old_logprobs`，update 现算 → ratio≈1 | `attach_behavior_logprobs` |
| outcome A 只在 last token + `zero_()` view → `|A|=0` | 广播 A 到全 response（float clone） |
| 日志 kl 误导 | 增加 `approx_kl_post` |

**明确不做：** 信任空转 P2 的 9.6%。

#### 2.6.2 v2 / v2_full（有学习，但任务退步）

**配置要点（v2_full）：** 热启动 `bc_sub_golddoc`；6 epoch（~22h）；tasks×group=4×6；grpo_passes=2；lr=5e-5；**截断过紧** `grpo_max_response_len=384`，`grpo_max_seq_len=768`。

Smoke：`frac_old=1`，`|A|≈0.8`，`kl_post>0`（更新真实）。

**训练曲线（退步）：**

| epoch | train meanR | frac gdoc | frac ans | eval acc (n=32) | kl_post |
|------:|------------:|----------:|---------:|----------------:|--------:|
| 0 | 0.42 | 0.29 | 0.54 | 3.1% | 0.14 |
| 2 | 0.08 | 0.04 | 0.25 | 3.1% | 0.08 |
| 5 | 0.13 | 0.13 | 0.13 | 3.1% | 0.07 |

**发现：** 优化器在动，但 gdoc/ans **相对 ep0 下滑**——毁 BC 先验，而非学更好搜索。全量 166 **主动中止**，不以空转 9.6% 对比。

**额外教训：** `response_len=384` 会让多轮 search **进不了 loss**；后续过程奖线必须拉长 response 窗。

---

### 2.7 转向 Step-progress 过程奖励 GRPO（Phase 3）— 关键转向

**为何必须转：**  
整局 `gold_doc_hit` + 全 token 同权广播 **归因不清**——不知道哪一次 search 推进了任务。v2_full 有 KL 却毁先验，正是粗归因症状。  
早期 hop/entity 过程奖则「人人有分」无学习。需要 **可区分、且贴到具体 search span** 的过程奖。

**改动（算法）：**

1. 每步 search 后算增量：`gold_doc_new` / `gold_ans_new` / `true_hop_advance`  
2. `R = Σ_t r_t + 0.3·ans − λ·cost`  
3. Sub 记录 search token **spans**；正/负优势按 `r_t` 落到对应 span（不是整段 response 同权）  
4. `exp: sub_only`（Main 冻结）；热启动 `bc_sub_golddoc`；lr=`1e-5`  
5. `grpo_max_response_len≥1024`（避免多轮 search 被砍光）  
6. 多卡：`rl/parallel_rollout.py`（GPU 0–3 采轨迹，GPU 4 做 GRPO）

**训练：**

| | Smoke | Full |
|--|-------|------|
| 时长 | ~3.7h | ~11.4h |
| 学习信号 | `frac_old=1`，`kl_post>0`，`frac_span=1` | 同左；**非空转** |
| train prog | ep0≈1.26 → ep1≈0.71 | 0.46–0.96 振荡，未像 v2 崩塌 |
| train frac_ans | — | ep0≈0.27 → ep3≈0.15（prog 冲高时 ans 掉） |
| 小 eval n=32 | — | ~3% |
| ckpt | — | `bc_sub_stepprog_grpo_full` (+ `_best`) |

**Holdout 166：**

| | Acc | mean gdoc | mean episode_progress |
|--|----:|----------:|----------------------:|
| multihop / golddoc BC | **12/166 = 7.2%** | ~0.295 | — |
| **stepprog full** | **11/166 = 6.6%** | **0.277** | **0.606** |

题级对照：vs golddoc 共对 9、独对 2/3；vs multihop 独对 4/5 → **小幅翻转，非系统性超过 BC**。

**Holdout 拆开：**

| | correct (11) | wrong (155) |
|--|-------------:|------------:|
| mean gdoc | **1.00** | 0.23 |
| mean prog | **2.87** | 0.45 |
| gdoc≥0.5 仍错 | — | **35** |
| prog≥1 仍错 | — | **35** |

例（有金标仍答错）：`Education` vs `Swahili poetry`；`2019` vs `2010`；错人名/错引用。

**根因（过程有信号、acc 不涨）：**

1. **奖励–任务脱节：** `r_t` 奖励新金标 doc / 答案串 / hop，**不直接奖励最终 EM**；prog≈0.61 而 acc 6.6%。  
2. **Progress 可被弱命中刷高：** snippet 出现答案串 ≠ 能推出最终答案。  
3. **Main 全程冻结：** 再会搜也不改 SPAWN/ANSWER/读 report。  
4. **略伤检索先验：** gdoc 0.277 < 0.295；acc 12→11。不同于 v2_full 腰斩——stepprog **没崩**，也 **没超过** 热启动。

```text
步级过程奖 ↑ → Sub 堆检索过程分 → 金标进上下文但 Main 仍错（35 题）
  → ans 权重仅 0.3 且 Main 不更新 → holdout ≈ 基线
```

**历史作用：**  
证明「可区分过程奖能优化 proxy」；也证明 **Sub-only 过程奖推不动最终 EM** → 必须解冻 Main（Phase 4）并做固定证据诊断（Phase 5）。  
**不要**用 `bc_sub_stepprog_grpo_full` 作生产权重；实现上可复用 span / step_progress 算子，权重从 BC 重开。

---

### 2.8 门控交替：解冻 Main（Phase 4，约 2026-08-12）

**动机：** 答对题全部 gdoc=1，但大量 gdoc=1 仍错 → 检索必要，**作答/调度是边际瓶颈**。Sub-only 已证过程奖≠EM。

**相对旧交替的改动：**

| 项 | 旧（§2.2） | 新（gated） |
|----|------------|-------------|
| Sub 过程项 | hop/entity 人人有分 | 可区分 step-progress / gdoc |
| Main 奖励 | 与 Sub 类似稠密 shaping | **以 ans 为主**（`1.0·ans − λ·cost`，可加 gdoc 门控） |
| 日程 | 每 epoch 双更 | 可先 `sub_only_epochs` 再交替 |
| 验收 | — | \|A\|、kl_post、frac_ans、holdout>12 |

**实现：** `resolve_reward_kwargs` / `ans_scale_without_gold_doc`；`AlternatingTrainer` 的 `reward_profile=sub|main`；parallel_rollout 同步双 adapter。

**Smoke（2026-08-12，~2.2h）：** `[sub]`/`[main]` 均 `|A|>0`、`kl_post>0`、`frac_old=1` → 过门控。

**Full short：** holdout **13/166 = 7.8%**；gdoc≈**0.307**；prog≈**0.632**。相对 BC **+1 题**（小增益，可选用）。

**Full long（再改长度）：**

- 动机：short 窗下 `trunc_resp` 仍高；拉到 `grpo_max_seq_len=8192`，`grpo_max_response_len=4096`  
- **结果：7/166 = 4.2%** → **有害**（长窗下过程奖更易 hacking）  
- **禁止**把 `rl_*_alt_gated_full_long` 当推荐权重  

**热启动建议：** `bc_main` + `bc_sub_golddoc`（或 multihop），**不要**用 stepprog full 作 Sub 初值。

---

### 2.9 Main-only 固定证据纯 EM + 配对评测（Phase 5，2026-08-14）

**动机：** full_long 掉到 4.2%；stepprog 大量「有金标仍答错」。隔离检验：**证据充分且 Sub 冻结时，Main 是否有可学习的 EM 信号。**

**改动：**

| 项 | 设定 |
|----|------|
| 窗 | 保持 8192 / 4096 |
| Sub | **冻结**（不更新、不重搜） |
| Report | 金标 doc 构造固定报告（要求答案在 evidence）；`data/bc/fixed_main_reports.jsonl` |
| Rollout | 注入 `fixed_reports` → **仅 ANSWER 一步**；同题 `group_size` 条 |
| Reward | **纯 EM**（`alpha_answer=1`，其余 α=0，`lambda_cost=0`） |
| 热启动 | `bc_main` |

**Smoke：** `|A|=0.15`，`kl_post>0`，`frac_old=1`，`trunc=0`；~10min。

**Full（~56min）：** 固定证据 eval（n=32）ep0 **75%** → 峰值 ep3 **84.4%（27/32）** → ep5 **78.1%**；best=`rl_main_only_em_full_best`。

**配对评测（关键）：**

| Arm | 结果 | 含义 |
|-----|------|------|
| fixed_em | **92/110 = 83.6%** | Main-best + 金标证据能答 |
| fixed_bc | **91/110 = 82.7%** | BC Main 几乎同样强 |
| live_em | **12/166 = 7.2%**（gdoc≈0.307） | Main-best + 冻 Sub 全链路 = BC |
| live_bc | **12/166 = 7.2%** | 对照 |
| **replay_em** | **12/166 = 7.2%**（overlap 110 上 12/110） | live Sub report 回灌 ANSWER-only |

同题 overlap 110：`fixed_ok_live_fail=80`，`replay_ok_live_fail=0`（replay≡live）。

**判定：** `fixed ≫ replay ≈ live` → 损失在 **Sub 证据/report**，**不是** SPAWN/ANSWER 调度。  
Main-only EM 权重接回全链路 **无增益**。

---

### 2.10 Oracle 子目标漏失诊断（Phase 6，2026-08-14）

**改动：** 冻 Main；对 live_em **154 失败题**：对比 live SPAWN vs 金标 title **oracle 子目标**，Sub 仍用 `bc_sub_golddoc` live 检索。

**结果（n=154）：**

| first_loss_stage | live SPAWN | oracle 子目标 |
|------------------|------------|---------------|
| **lost_at_retrieval** | **136 (88%)** | **70 (45%)** |
| lost_at_report | 16 (10%) | 24 (16%) |
| retained | 2 (1%) | **60 (39%)** |

| 辅指标 | live | oracle |
|--------|------|--------|
| snippets 含答案 | 11.7% | **54.5%** |
| report 含答案 | 1.9% | **39.0%** |
| gold_doc_hit | 25.3% | **84.4%** |

**分流：**

1. SPAWN 子目标很关键（gdoc 25%→84%，report 含答案 2%→39%）。  
2. 即使用 oracle，仍 **~45% 卡在检索** → 需训 Sub query/选文。  
3. **~16% 卡在 report** → 次要。  
4. 与 Phase 5 一致：瓶颈在证据链。

---

### 2.11 Passage 消融：gdoc=1 但 snippet 无答案（Phase 7.2）

**改动：** `scripts/ablate_gdoc_passage.py --fetch-missing`，看 512 截断 vs 全文无答案串。

| path | n | full_doc 含答案 | 接口截断 | 答案不在/不匹配 | snip1024 | snip2048 |
|------|---|-----------------|----------|-----------------|----------|----------|
| oracle | 48 | **43.8%** | 21 | 27 | 20.8% | 27.1% |
| live | 24 | **29.2%** | 7 | 17 | 8.3% | 16.7% |

**解读：** ~30–44% 属接口截断 → 值得试 snip↑ / get_document；多数仍是全文也检不出 EM 串 → 仍需训检索/选文。加大 snippet **只能部分**挽回（oracle 2048 仍仅 27%）。

同期 SPAWN 偏好构数：train 664 → **239** 对；chosen 含 snip≈49%、report≈31%（实现已归档）。

---

### 2.12 Live 检索接口消融（Phase 8.1）

**改动（协议外，冻权重）：** 只改 `BrowseCompPlusTools` 接口。

| 臂 | 含义 |
|----|------|
| baseline | snip=512 |
| snip2048 | snippet→2048 |
| autodoc | search 后自动 append top-5 query-window passage（2048） |
| getdoc | 启用 `get_document`（模型自选） |

**Holdout：**

| 臂 | EM | snip | report | gdoc | vs BC |
|----|-----|------|--------|------|-------|
| baseline snip512 | **12/166=7.2%** | 19.3% | 8.4% | 29.5% | — |
| **snip2048** | **17/166=10.2%** | 22.9% | 11.4% | 31.3% | **+5/−0** |
| autodoc | 16/166=9.6% | 23.5% | 11.4% | 33.1% | +4/−0 |
| getdoc | 14/166=8.4% | 17.5% | 9.6% | 31.3% | +5/−3 |

**结论：** 系列中 **最大 EM 涨幅**来自接口；**非官方对齐**。内部固化 snip2048 作 upper-bound；主榜仍按 512 报。

---

### 2.13 SPAWN-DPO 与 Sub query-DPO（Phase 7.1 / 8.2）

**SPAWN-DPO（Main）：** 采样 SPAWN → 冻 Sub 执行 → 用 snip/report/gdoc 构偏好。  
Holdout：**12/166 = 7.2%**（未抬 EM）。代码在 `archive/failed-experiments`。

**Sub query-DPO：**

| 项 | 设定 |
|----|------|
| 接口 | 固定 snip2048 |
| 偏好 | 同 SPAWN 下多样本 first-search query；`snippet_contains_answer` |
| 优化 | DPO **只优化 search-query assistant 段**；热启动 `bc_sub_golddoc` |
| 数据 | **113** 对 |

**Holdout（负面）：** **13/166 = 7.8%**（snip2048 基线 17/166）；snip **+0.6pp**，report↓，EM **−4（+1/−5）**。  
**不采用** `bc_sub_query_dpo`。

---

### 2.14 消融：冻结 query-DPO 检索，只换 BC report（Phase 8.2b，2026-08-17）

**问题：** 17→13 是共享 LoRA 伤了 report，还是检索证据本身更差？

**改动：**

1. 冻结 `trajectories/eval_sub_query_dpo_holdout` 的 search `metadata.results`  
2. `bc_sub_golddoc` 只跑 `_gen_report`（prompt **左截断 3072** tok，贴近 BC 训练上下文；否则长 tool 栈 OOM）  
3. Main `bc_main` **ANSWER-only**  
4. 对照：同一 ANSWER-only 灌回 **原始 query-DPO reports**

**结果：**

| 臂 | EM |
|----|-----|
| snip2048 live（BC） | **17/166 = 10.2%** |
| query-DPO live | **13/166 = 7.8%** |
| 原 DPO report → ANSWER-only | **14/166 = 8.4%**（≈ live；协议对照成立） |
| 同检索 + BC report 重生 → ANSWER-only | **3/166 = 1.8%** |

中间量（同一批冻结检索）：

- `answer_in_snippets` ≈ **17.5%**  
- 原 DPO report 含答案：**11/166**  
- BC 重生 report 含答案：**3/166**  
- 相对原 report：BC report **+0 / −11**

**判定：** **不支持**「主要是 report 负迁移、换回 BC 就能救」。退步更像 **query-DPO 检索/证据链**（外加长 tool 栈上 BC 报告生成不匹配）。

---

### 2.15 本地 Qwen3-32B LLM judge（Phase 8.3，2026-08-17）

**改动：** 按官方 `GRADER_TEMPLATE` + vLLM；权重经 ModelScope 下载（~62G）；独立环境 `qwen32b_judge`（避免污染训练 env）。

**全量复评** `outputs/eval_golddoc_holdout.jsonl`：

| 指标 | 结果 |
|------|------|
| Exact Match | **12/166 = 7.2%** |
| LLM judge | **12/166 = 7.2%** |
| 一致率 | **100%**（both=12，em_only=llm_only=0） |

**结论：** 当前低分不是「只被字符串 EM 冤枉」。

---

## 3. Holdout Exact Match 总表（166）

| 方法 | Acc | 角色 |
|------|-----|------|
| **BC Main + Sub multihop/golddoc（snip512）** | **12/166 = 7.2%** | **官方对齐生产基线** |
| Filtered multihop BC | ~6.0% | 差于基线 |
| Offline Sub GRPO v2 | 4/166 = 2.4% | 禁止 |
| Online gdoc GRPO 空转 | （曾报 9.6%，不可信） | 禁止引用 |
| Online gdoc GRPO v2_full | 小 eval~3%；train 退步 | 禁止 |
| Step-progress Sub-only | **11/166 = 6.6%** | 有学习、未超 BC |
| Gated alternating short | **13/166 = 7.8%** | 可选 +1 |
| Gated alternating full_long | **7/166 = 4.2%** | 禁止 |
| Main-only EM → live | 12/166 = 7.2% | 无增益 |
| SPAWN-DPO | 12/166 = 7.2% | 未抬 EM |
| **snip2048（协议外）** | **17/166 = 10.2%** | 内部 upper-bound |
| autodoc / getdoc | 16 / 14 | 次于 snip2048 |
| Sub query-DPO @ snip2048 | 13/166 = 7.8% | 相对 17 退步 |
| query-DPO search + BC report | 3/166 = 1.8% | 消融：换 report 无效 |
| Qwen3-32B 复评 golddoc | 与 EM 同 12/166 | 判分口径一致 |

---

## 4. 跨阶段发现（浓缩）

1. **瓶颈在证据链，不在 Main EM。** 固定证据 ≈84%；live ≈7%；Main-best 接 live 无增益。  
2. **调度不是主因。** replay live report ≡ live；fixed ≫ live。  
3. **过程奖励分两代：** hop/entity 无学习；step-progress 有学习但 EM 不涨，且逼出「解冻 Main」。  
4. **整局 gdoc GRPO** 易空转或毁先验；必须先验 KL/`|A|`/`old_logprobs`。  
5. **接口截断是真实杠杆，但是协议外。** snip512→2048：12→17。  
6. **偏好 DPO 未打通 snip→report→EM。**  
7. **query-DPO 退步不是「换 BC report 就能解释的负迁移」。**  
8. **EM 与本地 32B judge 一致**（golddoc 轨迹）。

---

## 5. 保留 / 丢弃

**保留权重：**

- `bc_main` + `bc_sub_golddoc` / `bc_sub_multihop` — 生产  
- 可选：`rl_*_alt_gated_full`（+best）— 7.8%  
- 诊断：`rl_main_only_em_full_best`

**不要当生产：** gdoc/stepprog/offline GRPO、full_long、SPAWN/query DPO、filtered multihop。  
失败脚本/配置：`archive/failed-experiments`。

---

## 6. 若继续

1. 官方对齐：snip512 + EM；提交前再跑 32B judge。  
2. 攻关：live 检索稳定拿到含答案证据（query/多跳/选文），勿再堆 Main EM 或当前式 first-query snip-DPO。  
3. snip2048 仅作内部 upper-bound，与 512 分列。  
4. 任何新 RL：先确认非空转（KL、|A|、权重差分），再开 holdout。

---

## 7. 产物索引

| 内容 | 路径 |
|------|------|
| 本报告 | `docs/SERIES_EXPERIMENT_REPORT.md` |
| Golddoc / stepprog / gated / 诊断全日志 | `docs/EXP_SUB_GOLDDOC_SEARCH.md` |
| hop/entity 过程奖长跑 | `docs/EXP_ALTERNATING_MULTIHOP_LONG.md` |
| Offline Sub GRPO | `docs/EXP_SUB_OFFLINE_GRPO.md` |
| Filtered multihop BC | `docs/EXP_FILTERED_MULTIHOP_SUB_SFT.md` |
| 架构与早期 SFT | `docs/ARCHITECTURE_AND_EXPERIMENTS.md` |
| 精简总表 | `docs/EXPERIMENT_SUMMARY.md` |
| 配对 Main 评测 | `outputs/paired_main_eval_summary.json` |
| Oracle 子目标诊断 | `outputs/diag_oracle_subgoal_summary.json` |
| 接口消融 | `outputs/iface_ablation_summary.json` |
| query-DPO×BC report | `outputs/ablate_qdpo_search_bc_report_compare.json` |
| 32B rejudge | `outputs/eval_golddoc_holdout_qwen32b_judge.jsonl` |
| 报告重生 | `scripts/regen_reports_fixed_search.py` |
| 32B 复评 | `scripts/run_rejudge_holdout_qwen32b.sh` |
