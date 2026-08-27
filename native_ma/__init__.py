"""Native Main–Sub multi-agent trajectory distillation (DeepSeek Harness + MiniMax)."""

from __future__ import annotations

from native_ma.protocol import PROMPT_SCHEMA_VERSION

SCHEMA_VERSION = "native_ma.raw.v1"
CONVERTER_VERSION = "native_ma.convert.v3"

__all__ = [
    "SCHEMA_VERSION",
    "CONVERTER_VERSION",
    "PROMPT_SCHEMA_VERSION",
]
