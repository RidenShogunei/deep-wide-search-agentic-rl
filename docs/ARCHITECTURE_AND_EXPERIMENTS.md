# Deep-Wide Search Agentic RL — 技术架构与实验记录

> 仓库：`/home/jinxu/deep-wide-search-agentic-rl`  
> 基准：BrowseComp-Plus（固定语料 + BM25 `search` / `get_document` + exact-match grader）  
> 底座模型：`Qwen/Qwen3.5-9B` + 双 LoRA（Main / Sub）  
> 文档日期：2026-07-30（依据当前仓库产物与配置整理）

---

## 1. 项目目标

在 BrowseComp-Plus 上验证 **深度/广度搜索的多智能体分工**：

- **Main（Planner）**：不直接调检索工具，只做 `SPAWN`（派子目标）或 `ANSWER`（交最终答案）。
- **Sub（Executor）**：按 goal/budget 调用 `search` / `get_document`，输出结构化 JSON report。
- **训练**：先 Behavioral Cloning（LoRA SFT），再 **Alternating GRPO**（冻一方、训另一方），GRPO 算子复用 veRL `core_algos`，不自研 advantage / policy loss。

```
题目
  → Main: SPAWN jobs[{goal, budget}, ...]
      → Sub: search / get_document → {claims, evidence, sources}
  → Main: 读 reports → 继续 SPAWN 或 ANSWER
  → Exact Match 打分 − λ · 工具成本 = episode reward
```

---

## 2. 技术架构

### 2.1 模块总览

```
┌─────────────────────────────────────────────────────────────┐
│                     scripts / train.py                       │
│  smoke_rollout · run_multi_agent_episode · train_rl · eval  │
└────────────┬───────────────────────────────┬────────────────┘
             │                               │
   ┌─────────▼─────────┐           ┌─────────▼─────────┐
   │   bc/ (SFT)       │           │   rl/ (GRPO)      │
   │ teacher / judge   │           │ AlternatingTrainer│
   │ convert runs→SFT  │           │ workers / buffer  │
   │ train_bc (PEFT)   │           │ grpo_verl / reward│
   └─────────┬─────────┘           └─────────┬─────────┘
             │                               │
             └──────────┬────────────────────┘
                        ▼
              ┌─────────────────────┐
              │ multi_agent/        │
              │ DualLoRAModel       │
              │ MainAgent / SubAgent│
              │ MultiAgentSearchWrap│
              │ schemas / trajectory│
              └──────────┬──────────┘
                         ▼
              ┌─────────────────────┐
              │ envs/browsecomp_plus│
              │ tools · evaluator   │
              │ dataset             │
              └──────────┬──────────┘
                         ▼
              BM25 index + decrypted queries
              (third_party/BrowseComp-Plus)
```

| 目录 | 职责 |
|------|------|
| `envs/browsecomp_plus/` | 冻结环境适配：BM25 检索、读文档、exact-match 评测 |
| `multi_agent/` | Main/Sub 协议、DualLoRA、episode 编排与轨迹落盘 |
| `bc/` | 官方 run → SFT、并行性 LLM judge、LoRA SFT 训练 |
| `rl/` | 双 Worker、Alternating 调度、veRL GRPO、reward、eval |
| `agent_loop/` | Phase-1 单智能体 tool loop |
| `configs/` | `bc_*.yaml`、`exp_*.yaml`、`multi_agent.yaml` |
| `checkpoints/` / `trajectories/` / `outputs/` | 模型、轨迹、评测产物（gitignore） |

### 2.2 DualLoRA：一份底座，两套适配器

`multi_agent/dual_lora.py`：

- 加载共享 `Qwen3.5-9B`
- PEFT 上挂两个 adapter：`main`、`sub`（默认 r=8, α=16，目标模块含 q/k/v/o 与 MLP）
- `set_adapter(role)` 切换；checkpoint 目录形如 `checkpoints/bc_main/main/`、`…/sub/`
- 推理时 `generate(role, messages, …)` 按角色激活对应 LoRA

### 2.3 Episode 协议（严格 JSON）

**Main 输出（二选一）：**

```json
{"action":"SPAWN","jobs":[{"goal":"Identify the 2010 paper with John Muir quote","budget":"3"}]}
```

```json
{"action":"ANSWER","answer":"Rona Weerasuriya"}
```

**Sub 工具调用：**

```xml
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>
<tool_call>{"name":"get_document","arguments":{"docid":"50045"}}</tool_call>
```

**Sub 结束报告：**

```json
{"claims":["..."],"evidence":["..."],"sources":["50045"]}
```

`MultiAgentSearchWrapper` 循环：最多 `max_main_rounds` 轮 Main；每次 SPAWN 可并行多个 job（受 `max_jobs_per_spawn` 限制）；Sub 每 job 最多 `sub_max_turns` 步工具。可选 `protocol_guard`：无 report 强制 SPAWN、有 report 强制 ANSWER（smoke 用）。

### 2.4 Reward

```text
R = answer_score − λ · cost
cost = (n_search + n_get_document) / cost_norm
```

默认 `λ=0.05`，`cost_norm=10`。`spawn_count` 记入 meta，但不进 cost（工具次数已反映检索开销）。

### 2.5 RL：Alternating GRPO

`AlternatingTrainer`（`rl/alternating_trainer.py`）每个 epoch：

1. **冻 Main** → 多智能体 rollout → 组 Sub token batch → veRL GRPO 更新 Sub → `checkpoints/rl_sub/`
2. **冻 Sub** → 重新 rollout → GRPO 更新 Main → `checkpoints/rl_main/`
3. Eval → `outputs/eval_*.json`

四套对比配置：

| Config | 行为 |
|--------|------|
| `exp_single` | 单智能体（Phase-1 风格） |
| `exp_shared` | Main/Sub 共用一个 LoRA |
| `exp_independent` | 双 LoRA，顺序更新、不 freeze |
| `exp_alternating` | 双 LoRA + 交替 freeze（主方法） |

GRPO 仅调用 veRL：`compute_grpo_outcome_advantage` + `compute_policy_loss`（见 `rl/grpo_verl.py`）。

---

## 3. 数据与划分

### 3.1 BrowseComp-Plus 与索引

- 解密题库：`data/browsecomp_plus_decrypted.jsonl`
- BM25：`indexes/bm25`（`scripts/setup_data.sh`）
- 官方教师 run：`data/decrypted_run_files/{bm25,qwen3-embed-8b}/{gpt5,o3}.jsonl`

### 3.2 Train / Holdout

`data/bc/split_ids.json`：

| 字段 | 值 |
|------|-----|
| `n_total` | 830 |
| `n_train` | 664（80%） |
| `n_holdout` | 166（20%） |

**约定：SFT 与 RL 训练只用 train ids；holdout 仅评测。**

### 3.3 SFT 数据现状

| 文件 | 条数 | 来源 | 说明 |
|------|------|------|------|
| `data/bc/sub_sft.jsonl` | 1750 | `browsecomp_plus_runs` | 官方单智能体 run 切成 Sub demo |
| `data/bc/parallel_judgments.jsonl` | 410 | MiniMax 并行性 judge | 标出可并行 subgoal / 依赖边 |
| `data/bc/main_sft.jsonl` | 861 | `runs_parallel_judge` | SPAWN 多阶段 + ANSWER（gold） |

Main 标签分布（约）：`spawn_stage_*` ≈ 591，`answer` = 270。  
Sub 标签：`run_sub_0/1/2` 各约 560–610（同一题切出的多段 Sub 轨迹）。

### 3.4 Main 数据构建详解（当前主力管线）

Main 的职责是 **分解问题宽度（SPAWN）** 与 **在报告足够时收敛答案（ANSWER）**。官方 BrowseComp-Plus run 却是 **单智能体串行 search**，没有 SPAWN/ANSWER 标签。因此 Main SFT 不能直接 replay run，而要做一层 **「串行轨迹 → 并行规划监督」** 的重构。

当前主力路径（产出 `data/bc/main_sft.jsonl`）：

```text
GPT-5 BM25 run（串行 searches）
    │
    ▼
bc/judge_parallel.py          # MiniMax：标 subgoals / 依赖边 / parallel_groups
    │
    ▼
data/bc/parallel_judgments.jsonl
    │
    ▼
bc/judgments_to_main_sft.py   # 按 stage 展开 SPAWN，再补 gold ANSWER
    │
    ▼
data/bc/main_sft.jsonl        # 861 demos / 270 queries（仅 train split）
```

另有一条早期备用路径：`bc/build_dataset.py` + `bc/teacher.py`，用题库自带的 **gold evidence docs** 合成「一发 SPAWN → 再 ANSWER」。目标粗、与真实检索轨迹脱节，**现已不用作主力 Main 数据**。

#### 为什么需要 LLM Judge？

单智能体 run 里，20 次 `search` 是一条时间线。对 Main 有用的监督信号是：

1. **哪些查询其实是独立子目标** → 可同时 SPAWN 多个 Sub（宽度）
2. **哪些必须等前序结果** → 应做成后续 stage（深度 / 依赖）
3. **每个子目标的自然语言 goal** → 比把整题塞给 Sub 更像规划器

Judge 不直接写 Main 的 chat；它只产出结构化「并行规划图」，再由脚本机械地翻成 Main 的 observation / action。

#### Step A：`judge_parallel.py`

- **输入**：`--runs`（默认 `data/decrypted_run_files/bm25/gpt5.jsonl`）里每题的 search query 列表 + 题面。
- **过滤**：可选 `--train-only`；默认要求至少 `--min-searches 4`；`--resume` 可重试失败行。
- **模型**：MiniMax OpenAI 兼容 API（`.env` 中 `MINIMAX_API_KEY` / `MINIMAX_MODEL`，默认 `MiniMax-M2.5`）。
- **输出 JSON schema**（强制）：

```json
{
  "subgoals": [{"id":"g1","description":"...","search_indices":[0,1]}],
  "edges": [{"from":"g1","to":"g2","reason":"..."}],
  "parallel_groups": [["g1","g2"],["g3"]],
  "parallelizable": true,
  "max_parallel_width": 2,
  "confidence": 0.9,
  "rationale": "..."
}
```

语义：

| 字段 | 含义 |
|------|------|
| `subgoals` | 把串行 searches 聚成若干规划子目标；`search_indices` 指回 run 里第几次 search |
| `edges` | 子目标依赖（后序需要前序命中信息） |
| `parallel_groups` | **每一内层 list = 一轮可同时 SPAWN 的 jobs**；外层 list 按 stage 顺序 |
| `parallelizable` | 几乎全串行依赖则 `false`（这类题 **不会** 进 Main SFT） |
| `confidence` | `[0,1]`；转 SFT 时默认要求 `≥ 0.6` |

现有 `parallel_judgments.jsonl`：**410** 条成功 judgment；其中 `parallelizable=true` **270**，`false` **140**；confidence 均值约 **0.86**（且全部 ≥ 0.6）。`parallel_groups` 长度多为 2–3 段（179 / 145），少数 4–6 段。

#### Step B：`judgments_to_main_sft.py` 如何展开成 demos

对每个 judgment（且 qid ∈ train、`parallelizable`、confidence ≥ 0.6、能对上 run）：

1. 按 `parallel_groups` **逐 stage** 生成一条 **SPAWN** demo。
2. 每个 stage 里的每个 subgoal → 一个 job：`{"goal": description[:200], "budget": "3"}`。
3. 用该 subgoal 的 `search_indices` 从官方 run 里取出对应 search 的 top hits，**合成伪 Sub report**（claims/evidence 截断 snippet，sources=docid），挂到 observation 的 `reports` 上，供 **下一 stage** 与最终 ANSWER 使用。
4. 所有 stage 结束后，再写一条 **ANSWER**，assistant 内容为题库 **gold answer**（不是模型生成的答案）。

防泄漏：默认 **禁止 holdout ids**；写出后若与 holdout 相交会直接 `SystemExit`。

Observation 字段与线上 `MainAgent.build_messages` 对齐：

```json
{
  "question": "...",
  "state": {"phase": "init|after_spawn", "spawned": N},
  "reports": [{"agent_id":"sub_0","goal":"...","report":{"claims":[],"evidence":[],"sources":[]}}],
  "budget": 8
}
```

`budget` 初始 8，每 SPAWN 一批 jobs 就减去 job 数（模拟资源消耗）。

#### 端到端例子：query_id=785（John Muir / 2010 论文 / 另一位共同作者）

官方 run 有 **20** 次串行 search。Judge 压成 4 个子目标、2 个并行阶段：

```text
Stage 0 可并行:  g1 找 2010 含 Muir 引语的论文与作者
                 g2 找 1974「第四所大学」且合并学院的高校
         依赖边: g2→g3, g1→g4, g3→g4
Stage 1 可并行:  g3 找 2023 年写孩子心理健康书的副教授
                 g4 确认另一位共同作者全名
```

由此生成 **3 条** Main SFT（tags = `spawn_stage_0` → `spawn_stage_1` → `answer`）：

**① `spawn_stage_0`** — 无 reports、phase=init：

```json
{"action":"SPAWN","jobs":[
  {"goal":"Identify the 2010 paper with John Muir 1901 quote and its co-authors","budget":"3"},
  {"goal":"Find which university was founded in 1974 as fourth university and absorbed another college","budget":"3"}
]}
```

**② `spawn_stage_1`** — observation 已带上 stage0 的伪 reports（`spawned=2`），再 SPAWN g3/g4。

**③ `answer`** — reports 累计 4 份后：

```json
{"action":"ANSWER","answer":"Rona Weerasuriya"}
```

（答案取自 BrowseComp-Plus gold 字段。）

#### 当前 `main_sft.jsonl` 统计

| 项 | 值 |
|----|-----|
| 使用的 query 数 | **270**（= parallelizable 且过置信度过滤的题） |
| 总 demo 数 | **861** |
| `spawn_stage_0` … `_5` | 270 / 227 / 83 / 8 / 2 / 1 |
| `answer` | **270**（每题恰好一条） |
| 每题 demo 数 | 多为 3（144 题）或 4（75 题）；仅 stage0+answer 的有 43 题 |
| 每次 SPAWN 的 job 数 | 均值 ≈ **2.03**；常见 1 或 2，少数一次塞 10+（Judge 过宽时的噪声） |
| gold 出现在 ANSWER 观测（reports 文本）里 | **65 / 270**（约 24%）— BM25 snippet 偶然含答案，存在捷径风险 |

#### 设计取舍与已知问题

| 点 | 说明 |
|----|------|
| **只保留 parallelizable** | 140 道「强串行」题被丢掉 → Main 很少学「必须单线深挖」的策略 |
| **伪 report ≠ 真 Sub** | claims 直接是检索 snippet，常含 title 噪声；与线上 Sub（可能输出 tool_call 垃圾）分布不一致 |
| **ANSWER 强监督 gold** | 教会「有 reports 就交标准答案」，但 reports 信息未必充分 → 可能学到「无视证据也能答」或「抄 report 里泄漏的答案」 |
| **goal 来自 Judge 描述** | 质量依赖 MiniMax；偶发过宽 `max_parallel_width`（甚至 >10）会进 SPAWN |
| **与 runtime 对齐** | user 模板、system prompt、JSON action schema 刻意对齐 `multi_agent/main_agent.py` / `schemas.MAIN_SYSTEM_PROMPT` |
| **上下文长度** | ANSWER demo 的 observation 可很长（多份 report）→ Main SFT 将 `max_length` 提到 **3072** 的原因 |

#### 复现命令

```bash
# 1) 并行性标注（可 resume；建议 train-only）
python bc/judge_parallel.py --train-only --n 0 --resume --workers 4 \
  --out data/bc/parallel_judgments.jsonl

# 2) 展开为 Main SFT（默认拒 holdout）
python bc/judgments_to_main_sft.py \
  --judgments data/bc/parallel_judgments.jsonl \
  --runs data/decrypted_run_files/bm25/gpt5.jsonl \
  --out data/bc/main_sft.jsonl

# 3) 训练
accelerate launch --num_processes 4 --mixed_precision bf16 \
  bc/train_bc.py --config configs/bc_main.yaml
```

#### 若要改进 Main 数据，优先方向

1. **ANSWER 观测去泄漏**：合成 report 时 scrub gold / 过短答案子串；或只用非命中证据。  
2. **负例 / 拒绝过早 ANSWER**：在 reports 不足时仍 SPAWN 的 demo；或「空 reports → 禁止 ANSWER」。  
3. **纳入 parallelizable=false**：学「单 job 深挖」或「串行 stage=1」。  
4. **收紧 SPAWN 宽度**：过滤 `len(jobs)>max_jobs_per_spawn`（线上常为 2）的 demos，与 `multi_agent.yaml` 对齐。  
5. **用真 Sub BC 重跑轨迹再标 Main**（闭环）：比「snippet 伪 report」更贴近部署分布。

---

## 4. SFT（Behavioral Cloning）过程与结果

SFT 走 **Transformers + PEFT + Accelerate**（`bc/train_bc.py`），**不用** veRL。默认 `assistant_only` + `expand_assistant_turns`（多 assistant 轮拆成多条样本）、`enable_thinking=false`、左截断。

### 4.1 Sub 数据构造（例子）

官方 GPT-5/o3 的串行 `search` 轨迹，经 `bc/convert_runs_to_sub_sft.py` 改写为：

1. 用搜索意图写成 Sub `goal`
2. 保留真实 `search` /（可选）`get_document` 工具 I/O
3. 末尾合成 JSON report（从命中 snippet 抽 claims/evidence/sources）

**示例（`sub_sft.jsonl` 首条，截断）：**

```text
[system] Sub Executor … 用 <tool_call> … 结束时只输出 JSON report

[user] Goal: Gather evidence for: 2010 paper quote "John Muir" 1901 …
       Context: {question: "There was a paper that included a quote from John Muir…"}

[assistant]
<tool_call>{"name":"search","arguments":{"query":"2010 paper quote \"John Muir\" …"}}</tool_call>

[user] [tool:search] Top results: docid=50045 … docid=57164 …

[assistant]
<tool_call>{"name":"get_document","arguments":{"docid":"50045"}}</tool_call>
… → 最终 {"claims":[…],"evidence":[…],"sources":[…]}
```

### 4.2 Main 数据构造

详见 **§3.4**。要点：MiniMax 把串行 search 标成 `parallel_groups` → 脚本按 stage 展开多条 SPAWN → 最后一条 gold ANSWER；observation 里的 Sub report 由官方 run 的 hit snippet **合成**，不是真实 Sub 策略。

### 4.3 Sub LoRA 训练轮次

| 版本 | Checkpoint | 关键设置 | Steps | mean_loss | 备注 |
|------|------------|----------|-------|-----------|------|
| **v1** | `checkpoints/bc_sub_v1_fullseq_20260729` | `max_length=1024`，全序列 loss（早期） | 1400 | **0.638** | 首版 Sub BC |
| **v2** | `checkpoints/bc_sub_v2_202607301354` | `max_length=1536`，`assistant_only`，expand turns，thinking off，左截断 | 3200 | **0.032** | 当前主力 Sub；loss 显著下降 |

配置演进见 `configs/bc_sub.yaml`（文档撰写时已指向更长上下文 / 更多 steps 的下一版意向：`max_length=2048`，`max_steps=3200`，`output_dir=checkpoints/bc_sub`）。

> **路径说明：** holdout 评测 summary 记录的是 `checkpoints/bc_sub`。磁盘上当前可见的是归档名 `bc_sub_v2_202607301354`（评测前后做过重命名/归档）；加载时请确认 `multi_agent.yaml` 的 `sub_adapter` 指向实际存在的目录。

### 4.4 Main LoRA 训练轮次

| 版本 | Checkpoint | 关键设置 | Steps | mean_loss | 备注 |
|------|------------|----------|-------|-----------|------|
| **len1024** | `checkpoints/bc_main_len1024_202607301037` | `max_length=1024` | 540 | **0.678** | ANSWER 观测（题+reports）大量被截断 |
| **len3072（当前）** | `checkpoints/bc_main` | `max_length=3072`，assistant_only，4 GPU | 1200 | **0.297** | 配置注释：ANSWER 均值 ~2267 token；3072 约覆盖 93% answer demo |

`configs/bc_main.yaml` 要点：`learning_rate=1e-4`，`batch_size=1`，`max_steps=1200`。

### 4.5 SFT 小结

- Sub：**v1 → v2** 主要改 loss mask / 上下文长度 / steps；v2 训练 loss 从 ~0.64 降到 ~0.03。
- Main：**拉长 `max_length` 是关键改动**；短上下文版本对 ANSWER 演示极不友好。
- 两边均关闭 Qwen thinking，避免污染协议 JSON。

---

## 5. 多智能体 Smoke 与 Alternating RL

### 5.1 协议 Smoke（早期 / protocol_guard）

```bash
python scripts/run_multi_agent_episode.py
```

轨迹示例：`trajectories/multi_agent/episode_7ba7c4b8-….json`（query_id=769）

| 步 | 角色 | 行为 |
|----|------|------|
| 0 | Main | SPAWN（goal≈整题，budget 默认） |
| 1 | Sub | `search` → report（claims 质量仍弱） |
| 2 | Main | ANSWER：`The University of the Free State` |

Gold：`Queen Arwa University`。此轮主要验证 **SPAWN → Sub tool → ANSWER** 通路，而非答题正确率。

### 5.2 Alternating GRPO Smoke（Phase-3）

```bash
python scripts/train_rl.py --config configs/exp_alternating.yaml
```

`outputs/train_alternating_summary.json`（1 epoch，约 228s）：

| 项 | 值 |
|----|-----|
| Sub GRPO loss | ≈ 0.047 |
| Main GRPO loss | ≈ −0.006 |
| Eval n | 4 |
| answer_accuracy | **0.0** |
| mean_reward | ≈ −0.014 |
| 平均 search_cost | 2.75 |
| 平均 spawn_count | 1.0 |

产物：`checkpoints/rl_main/`、`checkpoints/rl_sub/`、`outputs/eval_alternating_0.json`、`trajectories/rl_alternating/`。

**RL 轨迹例子**（`episode_1d2ba3f9-…`，query_id=771）：pred=`Bella Rose`，gold=`Vakkorama`，`answer_score=0`，`reward=-0.015`。说明交替更新通路已跑通，但 smoke 规模下尚无正确答题。

> 该次 RL smoke **未加载** BC 9B adapter（配置里 `main_adapter` / `sub_adapter` 仍为 null），属于底座 + 随机初始化 LoRA 的通路验收。正式实验应在 yaml 中指向 `checkpoints/bc_main` 与 Sub BC 目录。

---

## 6. Holdout 多智能体评测（BC 后）

### 6.1 设置

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_holdout_multi_agent.py \
  --config configs/multi_agent.yaml \
  --out outputs/eval_holdout_multi_agent.jsonl
```

| 项 | 值 |
|----|-----|
| Split | holdout 166 题 |
| Adapters | `bc_main` + `bc_sub`（见 summary） |
| `protocol_guard` | **false**（模型自主 SPAWN/ANSWER） |
| temperature | 0.0 |
| 本轮耗时 | ≈ 5822 s（~1.6 h） |

评测配置（`configs/multi_agent.yaml`）：`max_main_rounds=3`，`initial_budget=6`，`sub_max_turns=4`，`max_jobs_per_spawn=2`。

### 6.2 汇总结果

来自 `outputs/eval_holdout_multi_agent_summary.json`：

| 指标 | 数值 |
|------|------|
| holdout 题数 | 166 |
| 成功跑完并打分 | **19** |
| 运行错误 | **147** |
| accuracy（在 19 题上） | **0.0** |
| mean_answer_score | 0.0 |
| mean_reward | ≈ −0.03 |
| 成功样本中见过 SPAWN / Sub search / Sub report | 均为 100% |

**错误分类（166 行 jsonl）：**

| 类型 | 数量 | 说明 |
|------|------|------|
| CUDA / Tensor vs bool | **145** | 生成/加载路径上的运行时 bug（多数题未完成） |
| unknown parameter type | 2 | 其它异常 |
| 正常结束 | 19 | 协议走通但答案全错 |

结论：当前 holdout 数字主要反映 **（1）评测稳定性不足；（2）已完成 episode 上 Main 汇总与 Sub report 质量仍差**，尚不能代表 BrowseComp-Plus 真实能力上限。

### 6.3 具体例子 A — 协议正确、答案错（query_id=8）

轨迹：`trajectories/eval_holdout_multi_agent/episode_34bb9102-9725-4fbc-a176-8addfd48a288.json`

**题：** 90 年代短命美剧，主演分别「田纳西出生 / 加勒比移民 / 父亲当执法人员 30+ 年」。  
**Gold：** `Lush Life`  
**Pred：** `Actor born in Tennessee`

| Round | 行为（摘要） |
|-------|----------------|
| Main | SPAWN 两路：找田纳西出生演员；找加勒比移民演员 |
| Sub×2 | 各 `search` + `get_document`；**report 的 claims 多为复述 goal 或夹带 tool_call 原文** |
| Main | 再 SPAWN「父亲执法 30 年」相关 goal（重复触发） |
| Main | ANSWER 直接抄了弱 claim：`Actor born in Tennessee` |

**诊断：** 分工形状对了（宽搜索），但 Sub 未从文档抽出可核验事实；Main 在噪声 report 上「早答」。

### 6.4 具体例子 B — Sub 把 tool_call 写进 claims（query_id=74）

轨迹：`…/episode_fc4d67f8-5a19-4de7-8230-48801ddce90a.json`

**Gold：** `Maria Camille Dalmacio`  
**Pred：** `Yudy Araya`

Sub report 中出现类似：

```text
claims: ["<tool_call>{\"name\":\"get_document\",...}</tool_call>\nuser\n[tool:get_document] Document …"]
```

说明 **SFT 协议「结束时只输出 JSON、claims 为纯文本」尚未稳定泛化到推理**；`schemas.parse_sub_report` 虽有清洗，模型仍常把工具轨迹塞进 report。Main 随后在污染信息上给出人名猜测。

### 6.5 具体例子 C — Main 答非所问（query_id=127）

轨迹：`…/episode_1d2bd1e2-0889-49b2-a0a6-ecf3704a9125.json`

**题：** 求某学术文章致谢中的人名（约束含 2010s 奖项、东方科技公司创始人、19 世纪末政治家创办的大学、曾任军官等）。  
**Gold：** `Bruce Chapman`  
**Pred：** `University of the Philippines`

Main 先 SPAWN「找 19 世纪末政治家创办的大学」「军官出身学者」等，最终把 **中间实体（大学）** 当成最终答案，未收敛到「被致谢的人」。

### 6.6 已完成 19 题的 pred vs gold（摘录）

| qid | gold（截断） | pred（截断） |
|-----|--------------|--------------|
| 8 | Lush Life | Actor born in Tennessee |
| 12 | Kanaria; seven | Demiurge, 3 |
| 55 | Biswaranjan Chattapadhyay | （泄漏成 get_document tool 文本） |
| 60 | Advanced Coal and Energy Research Center | Center for Carbon Negative Technologies |
| 74 | Maria Camille Dalmacio | Yudy Araya |
| 92 | Goat Flower | Nona Voltaire |
| 107 | November 5th, 2019 | 20 November 2015 |
| 127 | Bruce Chapman | University of the Philippines |

可见：偶有「同领域近义」猜测（如 qid=60），但 **无 exact match**；另有多例 Main 输出混入 Sub 工具串。

---

## 7. Checkpoint 地图（当前磁盘）

```
checkpoints/
  bc_main/                         # Main SFT 当前（len 3072, 1200 steps）
  bc_main_len1024_202607301037/    # Main 短上下文对照
  bc_sub_v1_fullseq_20260729/      # Sub SFT v1
  bc_sub_v2_202607301354/          # Sub SFT v2（主力）
  rl_main/  rl_sub/                # Alternating GRPO smoke
  smoke_grpo/                      # Phase-1 单智能体 GRPO smoke
```

数据归档：`data/bc/archive/sub_sft_v2_202607301354.jsonl`。

---

## 8. 端到端复现命令（简表）

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Multi_ScienceWorld
cd ~/deep-wide-search-agentic-rl
export HF_ENDPOINT=https://hf-mirror.com
export JAVA_HOME=$(dirname $(dirname $(readlink -f $(which java))))

# 数据（已完成可跳过）
bash scripts/setup_data.sh

# Sub / Main SFT
python bc/convert_runs_to_sub_sft.py --runs data/decrypted_run_files/bm25/gpt5.jsonl \
  --out data/bc/sub_sft.jsonl --n 200
# （Main）judge_parallel → judgments_to_main_sft，或沿用现有 main_sft.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --mixed_precision bf16 \
  bc/train_bc.py --config configs/bc_sub.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --mixed_precision bf16 \
  bc/train_bc.py --config configs/bc_main.yaml

# 多智能体单题
python scripts/run_multi_agent_episode.py

# Alternating RL
python scripts/train_rl.py --config configs/exp_alternating.yaml

# Holdout 评测
python scripts/eval_holdout_multi_agent.py --config configs/multi_agent.yaml --resume
```

---

## 9. 现状判断与后续优先级

**已打通：** BrowseComp-Plus 环境、Main/Sub 协议与轨迹、DualLoRA BC、Alternating GRPO 调度与 checkpoint、holdout 评测脚本与产物；multihop SearchState / Sub SFT；gold-doc BC 与 online Sub GRPO 实验链。

**Holdout 当前推荐：** `checkpoints/bc_main` + `checkpoints/bc_sub_multihop`（或 `bc_sub_golddoc`）→ **12/166 = 7.2%**。  
**系列实验收束总结：** 见 [`EXPERIMENT_SUMMARY.md`](EXPERIMENT_SUMMARY.md)。  
Gold-doc / online GRPO / 接口消融 / 偏好训练全貌见 [`EXP_SUB_GOLDDOC_SEARCH.md`](EXP_SUB_GOLDDOC_SEARCH.md)。  
失败实验代码在分支 **`archive/failed-experiments`**（不在 `main`）。

**主要瓶颈（按优先级）：**

1. **多跳检索行为**：失败多为 gold 不进 top-5；agent query 过贴原题约束、缺少 entity→re-search。
2. **整局 outcome GRPO 归因不足**：v2_full 有真实 KL/`|A|` 但 train gdoc/ans 下滑；需步级前进信号（step-progress）。
3. **hop/entity 过程奖无效**：见 [`EXP_ALTERNATING_MULTIHOP_LONG.md`](EXP_ALTERNATING_MULTIHOP_LONG.md)。
4. **小 eval（n=32）噪声大**，不能代替 holdout 166。

**建议下一实验顺序：** Step-progress GRPO（每步 `gold_doc_new` 等）smoke → full → holdout 对比 7.2%。

---

## 10. veRL 集成策略（Route B）

**不改造 veRL 源码。** 决策与分阶段见 [`ROUTE_B_VERL_BRIDGE.md`](ROUTE_B_VERL_BRIDGE.md)：

- 现状 / B0：只用 `core_algos`（`rl/grpo_verl.py`）
- B1：`rl/verl_bridge/backends.py` — `LocalHFBackend` / `VerlServerBackend` 抽象
- B2：用 veRL `LLMServerClient` 加速 generate，Alternating 仍在本仓
- B3：可选本仓 `MainSubAgentLoop`（注册进 AgentLoopManager），**不做**双策略 RayPPO

---

## 11. 参考

- BrowseComp-Plus：https://arxiv.org/abs/2508.06600  
- veRL：https://github.com/volcengine/verl  
- 仓库 README：`../README.md`  
- 相关实现计划：`.cursor/plans/browsecomp-plus_verl_*.plan.md`、`main_sub_multiagent_*.plan.md`、`alternating_main_sub_rl_*.plan.md`
- Multihop 过程奖励长跑（负结果）：[`EXP_ALTERNATING_MULTIHOP_LONG.md`](EXP_ALTERNATING_MULTIHOP_LONG.md)
- Gold-doc BC / online Sub GRPO / stepprog holdout 与交替解冻 Main 提案：[`EXP_SUB_GOLDDOC_SEARCH.md`](EXP_SUB_GOLDDOC_SEARCH.md)
- Filtered multihop Sub SFT：[`EXP_FILTERED_MULTIHOP_SUB_SFT.md`](EXP_FILTERED_MULTIHOP_SUB_SFT.md)
- Offline Sub GRPO（负结果）：[`EXP_SUB_OFFLINE_GRPO.md`](EXP_SUB_OFFLINE_GRPO.md)
