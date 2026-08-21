"""Load pinned version lock metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_LOCK = Path(__file__).resolve().parent / "versions.lock.json"


def load_versions_lock() -> dict[str, Any]:
    if not _LOCK.exists():
        return {}
    return json.loads(_LOCK.read_text(encoding="utf-8"))
