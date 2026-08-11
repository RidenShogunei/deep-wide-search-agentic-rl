# Route B：借 veRL 做 rollout，不改 veRL

> 决策：走 **B（借壳不改库）**，不 fork / 不改 veRL 源码。  
> 本仓继续拥有：Main/Sub 协议、DualLoRA、Alternating 调度、credit assignment。  
> veRL 只提供：可选的高速 generate（`LLMServerClient` / vLLM·SGLang）+ 已有的 `core_algos` GRPO。

---

## 1. 硬边界（不可越）

| 留在本仓 | 可用 veRL，但不改其源码 |
|----------|-------------------------|
| `MultiAgentSearchWrapper` 协议状态机 | `verl.experimental.agent_loop.AgentLoopBase`（**子类写在本仓**） |
| `AlternatingTrainer` 冻 Main/训 Sub 等 | `LLMServerClient.generate`（token-in/out） |
| DualLoRA / 双 checkpoint / role-split buffer | `core_algos.compute_grpo_*`（已在用） |
| BrowseComp tools + reward | （可选）`AgentLoopManager` 只做 **并行采样调度** |

**禁止：** 把双策略 update 塞进 `RayPPOTrainer` 默认一步更新；禁止改 `site-packages/verl`。

---

## 2. 架构

```text
                 ┌──────────────────────────────┐
                 │  AlternatingTrainer (本仓)    │
                 │  freeze / re-rollout / GRPO   │
                 └──────────────┬───────────────┘
                                │
              ┌─────────────────▼─────────────────┐
              │  MultiAgentSearchWrapper (本仓)   │
              │  SPAWN ↔ Sub tools ↔ ANSWER       │
              └─────────────────┬─────────────────┘
                                │ generate_fn(role, messages)
              ┌─────────────────▼─────────────────┐
              │  RolloutBackend (本仓协议)        │
              │  · LocalHFBackend   ← 现状        │
              │  · VerlServerBackend← Route B     │
              └─────────────────┬─────────────────┘
                                │
              ┌─────────────────▼─────────────────┐
              │  veRL LLMServerClient / vLLM      │
              │  （可选：按 role 路由到不同        │
              │   server 或同一 server + LoRA名） │
              └───────────────────────────────────┘
```

可选增强：本仓注册 `MainSubAgentLoop(AgentLoopBase)`，让 `AgentLoopManager` 并行跑很多 episode；**每个 episode 结束后**仍把 `extra_fields["rl_steps"]` 交回 `AlternatingTrainer`，由本仓做 role-split GRPO。veRL **不负责** 交替 update。

---

## 3. 分阶段

### B0 — 已完成（现状）

- `rl/grpo_verl.py` 调 `core_algos`
- 进程内 DualLoRA + Wrapper + AlternatingTrainer

### B1 — Backend 抽象（先做，风险低）

- 定义 `RolloutBackend.generate(role, messages, ...)`
- `LocalHFBackend` 包装现有 `DualLoRAModel.generate`
- `AlternatingTrainer` / eval 脚本改为注入 backend（行为不变）

### B2 — VerlServerBackend（要吞吐时再做）

- 启动 veRL async LLM server（或裸 vLLM）加载 Qwen+LoRA
- Main/Sub：**优先两份 server**（各挂一个 adapter），避免热切换踩坑；退而求其次同一 server + LoRA 名路由
- Wrapper 的 `generate_fn` 换成 server 调用；token ids 必须 **token-in/token-out**（对齐 veRL 文档，避免 chat template 重编码漂移）

### B3 — 可选 `MainSubAgentLoop`

- 本仓 `agent_loop/main_sub_agent_loop.py` 继承 `AgentLoopBase`
- `run()` 内部复用 Wrapper 逻辑，但 generate 走 `self.server_manager`
- 产出写入 `extra_fields`：`rl_steps` / `role` / `reward`；**不要**指望单条 `AgentLoopOutput` 同时表达双策略最优 credit
- 用 config 指向本仓类路径；**不修改** veRL 包内文件

### B4 — 明确不做

- 双 actor 写进 `RayPPOTrainer`
- 用 prompt 角色扮演冒充 DualLoRA 当最终方案
- 为了接 veRL 改掉 SPAWN/ANSWER JSON 协议（除非 BC 数据同步重做）

---

## 4. 与「单策略 AgentLoop」的关系

单智能体 baseline（Phase-1）以后可以真正挂 `ToolAgentLoop` + `RayPPOTrainer`，与 Main/Sub **分流**：

- `exp_single` → 可走标准 veRL agentic RL  
- `exp_alternating` → 永远走本仓 Alternating + Backend B  

不要强行一个 trainer 配置打天下。

---

## 5. 验收标准

| 阶段 | 验收 |
|------|------|
| B1 | 现有 `train_rl.py --config exp_alternating` 行为不变，仅多一层 backend |
| B2 | 同一批题，server backend 与 HF backend 的 SPAWN/工具协议一致；token ids 可反传 GRPO |
| B3 | `AgentLoopManager` 能并行采 N 条 Main/Sub episode，metrics 仍由本仓 Alternating 写出 |

---

## 6. 代码落点

```
docs/ROUTE_B_VERL_BRIDGE.md          # 本文
rl/verl_bridge/
  __init__.py
  backends.py                        # RolloutBackend + LocalHF + Verl stub
  main_sub_agent_loop.py             # 可选 AgentLoopBase 子类骨架
configs/exp_alternating_verl_b.yaml  # 预留：backend: verl_server
```

实现顺序：**B1 →（BC/评测稳住后）B2 → 需要大规模采样时再 B3**。
