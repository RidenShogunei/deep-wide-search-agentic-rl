# 实验总结（BrowseComp-Plus DualLoRA）

> 日期：2026-07 → 2026-08-17  
> 模型：Qwen3.5-9B + Main/Sub LoRA  
> 评测：自定义 holdout **166** 题，默认 **Exact Match**（非官方 Qwen3-32B judge）  
> 检索协议（官方对齐）：BM25 **top-5**、`snippet_max_tokens=512`、`get_document=false`

**叙事完整版（原因 → 路径 → 发现）：** [`SERIES_EXPERIMENT_REPORT.md`](SERIES_EXPERIMENT_REPORT.md)  
**下一步（分支 `exp/process-grpo-cfgroup`）：** 同状态反事实 Query Process-GRPO — [`EXP_PROCESS_GRPO_CFGROUP.md`](EXP_PROCESS_GRPO_CFGROUP.md)（先 signal audit，不拆 Query/Report LoRA，不训 Spawn）。  
详细过程见 `docs/EXP_SUB_GOLDDOC_SEARCH.md` 及同目录其它 `EXP_*.md`。  
**失败实验代码/配置不在 `main`：** 完整快照在分支 [`archive/failed-experiments`](https://github.com/RidenShogunei/deep-wide-search-agentic-rl/tree/archive/failed-experiments)（含原 `configs/archive/`、SPAWN/query DPO 构数与训练脚本等）。

---

## 1. 最终结论（一句话）

**全链路瓶颈是「活检索经常拿不到含答案的证据」**（query/选文 + 512 截断），不是 Main 的 Exact Match 技能，也不是单纯 SPAWN/ANSWER 调度。  
在官方对齐口径下，**没有稳定、可部署的显著 EM 提升**；生产锚点仍是 BC adapters。

---

## 2. 推荐保留的权重（本地 `checkpoints/`，gitignore）

| Adapter | 用途 |
|---------|------|
| **`bc_main`** | 生产 Main |
| **`bc_sub_multihop` / `bc_sub_golddoc`** | 生产 Sub（holdout 打平 7.2%） |
| `rl_*_alt_gated_full` (+best) | 可选：gated short GRPO，**13/166=7.8%**（+1，噪声级） |
| `rl_main_only_em_full_best` | 诊断：固定证据下 Main 可达 ~84% EM |

**已删除的失败权重**（清单见 `checkpoints/_archive_deleted_list/REMOVED.txt`）：  
gdoc GRPO 全系列、stepprog、offline GRPO、full_long、naive/ret/mh 中间产物、spawn/query DPO、旧 dated BC 备份等（约释出 4.5G）。

---

## 3. Holdout 结果总表（Exact Match / 166）

| 方法 | Acc | 结论 |
|------|-----|------|
| **BC Main + Sub multihop/golddoc（snip512）** | **12/166 = 7.2%** | **官方对齐生产基线** |
| Gated alternating full（短窗） | 13/166 = 7.8% | +1 题；可选用，非必需 |
| Gated full_long（8192/4096） | 7/166 = 4.2% | 有害 |
| Stepprog Sub-only full | 11/166 = 6.6% | 不超基线 |
| Online gdoc GRPO v2_full | 崩/退步 | 禁止 |
| Offline Sub GRPO v2 | 4/166 = 2.4% | 禁止 |
| SPAWN-DPO Main + 冻 Sub | 12/166 = 7.2% | 未抬 EM |
| **snip2048 接口消融**（协议外） | **17/166 = 10.2%** | 最大涨幅；**非官方对齐** |
| autodoc / getdoc 消融 | 16 / 14 | 次于 snip2048 |
| Sub query-DPO（snip2048） | 13/166 = 7.8% | 相对 snip2048 退步；禁止 |

---

## 4. 诊断链（为什么训不动全链路）

1. **Main-only + 固定金标报告** → EM ≈ **84%** → Main 会读充分证据。  
2. **同一 Main 接 live Sub** → 回到 ~**7%**；**replay live reports** ≈ live → 损失在 **Sub 证据/report**，不在调度。  
3. **Oracle title SPAWN**（金标文档标题拼子目标）→ gdoc 大涨、report 含答案升，但仍大量 **lost_at_retrieval**。  
4. **离线 passage**：gold doc 命中但 512 无答案时，约 30–44% 属截断，多数仍是全文无 EM 串 / 检错文。  
5. **SPAWN 偏好 / Sub query 偏好（当前构数）** → 未打通 **snip→report→EM**。

---

## 5. 接口与评测口径

| 口径 | 设定 | 说明 |
|------|------|------|
| **官方主评测对齐** | k=5, snip=512, 无 get_document | 与 BrowseComp-Plus CLI 默认一致 |
| 协议外消融 | snip2048 / autodoc | 证明截断有贡献，不能当主榜分 |
| Agent 形态 | Main–Sub 双角色 | 官方单 agent 主榜形态不同 |
| 你们判分 | Exact Match | 官方提交用 **Qwen3-32B** LLM judge |

本地 32B judge：`scripts/run_rejudge_holdout_qwen32b.sh`（ModelScope 下载权重）。

---

## 6. 代码与分支约定

- **`main`**：生产链路 + 有效诊断（iface 消融、Main-only、oracle/paired、32B rejudge）。  
- **`archive/failed-experiments`**：证伪实验的配置与训练/构数脚本（gdoc/stepprog/offline GRPO、SPAWN/query DPO 等），避免主分支堆积。  
- **勿在 `main` 默认启用** 归档分支上的失败训练入口。

---

## 7. 建议下一步（若继续）

1. 官方对齐报数：始终 **snip512 + EM**；提交前再跑 **Qwen3-32B judge**。  
2. 攻关点仍在 **检索拿得到答案证据**（更好 query/多跳/选文），而非再堆 Main EM / 当前式 first-query snip-DPO。  
3. 需要涨分且接受协议外：可固化 snip2048 作内部 upper-bound，与 512 分列报告。
