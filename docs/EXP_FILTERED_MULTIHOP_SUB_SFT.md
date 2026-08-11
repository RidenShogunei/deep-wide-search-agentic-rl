# Filtered Multihop Sub SFT（Offline / Reward-Weighted BC）

> 日期：2026-08-04  
> 状态：数据已构建；Sub LoRA 训练中 → 完成后 holdout 对比 7.2% 基线

## 动机

Online Alternating GRPO（过程奖励）几乎无策略更新。失败主因是 Sub **不会有效搜查**。  
改用 teacher 轨迹（gpt5 / o3）做 **reward-filtered BC**：只保留「有 hop + 检索到有用内容」的链。

## 数据

```bash
python bc/build_filtered_multihop_sub_sft.py \
  --runs data/decrypted_run_files/bm25/gpt5.jsonl \
         data/decrypted_run_files/bm25/o3.jsonl \
  --out data/bc/sub_sft_multihop_filtered.jsonl \
  --train-split-only --require-useful-retrieval --upsample-gold-doc 2
```

| 项 | 值 |
|----|-----|
| 输出 | `data/bc/sub_sft_multihop_filtered.jsonl` |
| 统计 | `data/bc/sub_sft_multihop_filtered.jsonl.stats.json` |
| 过滤 | train-only；require hop；`gold_doc_hit ∨ retrieval_hit` |
| 加权 | `gold_doc_hit` demo ×2 |
| 结果 | **533** unique demos → **1055** 行（含 upsample）；**375** 题；frac_gdoc≈**0.98** |

脚本：`bc/build_filtered_multihop_sub_sft.py`  
配置：`configs/bc_sub_multihop_filtered.yaml` → `checkpoints/bc_sub_multihop_filtered`  
评测：`configs/eval_multihop_filtered_holdout.yaml`（Main=`bc_main`）

## 训练

多卡 DDP 曾 NCCL timeout；改为 **单卡 GPU4**：

```bash
CUDA_VISIBLE_DEVICES=4 python -u bc/train_bc.py \
  --config configs/bc_sub_multihop_filtered.yaml
```

- `max_length=1536`，`max_steps=1500`，expand assistant turns → ~7383 examples  
- 日志：`outputs/bc_sub_multihop_filtered_train.log`

## Holdout（训练结束后）

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_holdout_multi_agent.py \
  --config configs/eval_multihop_filtered_holdout.yaml
```

对比基线：`bc_main` + `bc_sub_multihop` = **12/166 = 7.2%**。
