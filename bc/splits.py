"""Deterministic BrowseComp-Plus train / holdout split (anti-leakage)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable


DEFAULT_SPLIT_PATH = Path(__file__).resolve().parents[1] / "data" / "bc" / "split_ids.json"


def all_query_ids(decrypted_jsonl: str | Path) -> list[str]:
    ids: list[str] = []
    with Path(decrypted_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids.append(str(json.loads(line)["query_id"]))
    return ids


def build_split(
    query_ids: Iterable[str],
    *,
    holdout_ratio: float = 0.2,
    seed: int = 0,
) -> dict[str, list[str]]:
    ids = sorted({str(x) for x in query_ids}, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n_hold = max(1, int(round(len(shuffled) * holdout_ratio)))
    holdout = sorted(shuffled[:n_hold], key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    train = sorted(shuffled[n_hold:], key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    return {
        "seed": seed,
        "holdout_ratio": holdout_ratio,
        "n_total": len(ids),
        "n_train": len(train),
        "n_holdout": len(holdout),
        "train_ids": train,
        "holdout_ids": holdout,
    }


def save_split(split: dict, path: str | Path = DEFAULT_SPLIT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return path


def load_or_create_split(
    decrypted_jsonl: str | Path,
    path: str | Path = DEFAULT_SPLIT_PATH,
    *,
    holdout_ratio: float = 0.2,
    seed: int = 0,
) -> dict:
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    split = build_split(
        all_query_ids(decrypted_jsonl), holdout_ratio=holdout_ratio, seed=seed
    )
    save_split(split, path)
    return split


def contains_answer(text: str, answer: str) -> bool:
    """Conservative leak check: skip very short answers to avoid false positives."""
    ans = (answer or "").strip()
    if len(ans) < 3:
        return False
    return ans in (text or "")


def message_blob_has_answer(messages: list[dict], answer: str) -> bool:
    blob = "\n".join(m.get("content") or "" for m in messages)
    return contains_answer(blob, answer)
