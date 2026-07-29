"""Dataset helpers for BrowseComp-Plus (decrypt + veRL parquet export)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

# Official BrowseComp-Plus query template (with search + get_document)
QUERY_TEMPLATE = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search and get_document tools provided. Please perform reasoning and use the tools step by step, in an interleaved manner. You may use the search and get_document tools multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()


def load_decrypted_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "query_id": str(obj["query_id"]),
                    "question": obj["query"],
                    "answer": obj["answer"],
                    "evidence_docs": obj.get("evidence_docs"),
                    "gold_docs": obj.get("gold_docs"),
                }
            )
    return rows


def format_prompt(question: str) -> str:
    return QUERY_TEMPLATE.format(Question=question)


def to_verl_rows(
    tasks: list[dict[str, Any]],
    data_source: str = "browsecomp_plus",
) -> list[dict[str, Any]]:
    """Convert tasks to veRL RLHFDataset-compatible records."""
    out = []
    for t in tasks:
        prompt = format_prompt(t["question"])
        out.append(
            {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": prompt}],
                "ability": "deep_search",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": t["answer"],
                },
                "extra_info": {
                    "query_id": t["query_id"],
                    "question": t["question"],
                    "answer": t["answer"],
                    "split": "train",
                    "index": t["query_id"],
                },
            }
        )
    return out


def export_parquet(
    tasks: list[dict[str, Any]],
    output_path: str | Path,
    data_source: str = "browsecomp_plus",
) -> Path:
    import pandas as pd

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = to_verl_rows(tasks, data_source=data_source)
    df = pd.DataFrame(rows)
    df.to_parquet(output_path, index=False)
    return output_path


def sample_tasks(
    tasks: list[dict[str, Any]],
    n: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    if n >= len(tasks):
        return list(tasks)
    rng = random.Random(seed)
    return rng.sample(list(tasks), n)


def ensure_smoke_dataset(
    decrypted_jsonl: str | Path,
    train_parquet: str | Path,
    val_parquet: str | Path,
    n_train: int = 16,
    n_val: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    tasks = load_decrypted_jsonl(decrypted_jsonl)
    train = sample_tasks(tasks, n_train, seed=seed)
    # disjoint val if possible
    remain = [t for t in tasks if t["query_id"] not in {x["query_id"] for x in train}]
    val = sample_tasks(remain if remain else tasks, n_val, seed=seed + 1)
    export_parquet(train, train_parquet)
    export_parquet(val, val_parquet)
    return {"n_total": len(tasks), "n_train": len(train), "n_val": len(val)}
