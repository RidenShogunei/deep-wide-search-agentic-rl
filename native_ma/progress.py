"""Console progress for native_ma pilot runs (Harness is headless; we print ourselves)."""

from __future__ import annotations

import sys
from typing import Any


def _short(text: str, n: int = 160) -> str:
    s = " ".join((text or "").split())
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


class Progress:
    """Flushing console logger. Harness SDK has no TUI in library mode."""

    def __init__(self, enabled: bool = True, stream=None):
        self.enabled = enabled
        self.stream = stream or sys.stderr

    def log(self, msg: str) -> None:
        if not self.enabled:
            return
        print(msg, file=self.stream, flush=True)

    def section(self, title: str) -> None:
        self.log(f"\n=== {title} ===")

    def main(self, msg: str) -> None:
        self.log(f"[main] {msg}")

    def sub(self, msg: str) -> None:
        self.log(f"[sub]  {msg}")

    def harness_event(self, role: str, event: dict[str, Any]) -> None:
        """Best-effort live line from Harness session.event payloads."""
        if not self.enabled:
            return
        et = str(event.get("type") or "")
        if et == "turn/start":
            self.log(f"[{role}] harness turn/start")
            return
        if et == "turn/end":
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            reason = data.get("reason") if isinstance(data, dict) else None
            kind = (
                reason.get("kind")
                if isinstance(reason, dict)
                else None
            )
            self.log(f"[{role}] harness turn/end kind={kind}")
            return
        if et == "assistant/message":
            text = _extract_assistant_text(event)
            if not text:
                return
            from native_ma.protocol import strip_think_blocks

            visible = strip_think_blocks(text).strip()
            if not visible:
                return
            self.log(f"[{role}] model> {_short(visible, 220)}")
            return


def _extract_assistant_text(event: dict[str, Any]) -> str:
    data = event.get("data")
    if not isinstance(data, dict):
        return ""
    message = data.get("message")
    owner = message if isinstance(message, dict) else data
    content = owner.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "".join(parts)
