"""Shared env bootstrap for native_ma scripts."""

from __future__ import annotations

import os
from pathlib import Path


def bootstrap_env(root: Path | None = None) -> None:
    root = root or Path(__file__).resolve().parents[1]
    os.environ.setdefault("OPENAI_API_KEY", "sk-dummy")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from dotenv import load_dotenv

        load_dotenv(root / ".env", override=False)
    except Exception:
        pass
