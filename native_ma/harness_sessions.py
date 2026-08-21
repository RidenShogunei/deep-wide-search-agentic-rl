"""DeepSeek Harness session factory for isolated Main/Sub agents."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from native_ma.minimax_client import MiniMaxClient
from native_ma.protocol import MAIN_SYSTEM_PROMPT, SUB_SYSTEM_PROMPT
from native_ma.versions_util import load_versions_lock


@dataclass
class SessionTurnResult:
    session_id: str
    text: str
    backend: str  # harness | minimax_direct
    latency_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    harness_events: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "text": self.text,
            "backend": self.backend,
            "latency_s": self.latency_s,
            "usage": self.usage,
            "error": self.error,
        }


class AgentSession:
    """Isolated agent session (Main or Sub).

    Prefers DeepSeek Harness when available; falls back to MiniMax direct chat
    while still using a unique session_id and durable message log so Main/Sub
    never share context.
    """

    def __init__(
        self,
        role: str,
        *,
        system_prompt: str,
        session_root: str | Path,
        session_id: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        prefer_harness: bool = True,
        workspace: str | Path | None = None,
    ):
        self.role = role
        self.system_prompt = system_prompt
        self.session_id = session_id or f"{role}-{uuid.uuid4().hex[:12]}"
        self.session_root = Path(session_root)
        self.session_root.mkdir(parents=True, exist_ok=True)
        self.model = model or os.environ.get("MINIMAX_MODEL") or "MiniMax-M3"
        self.base_url = (
            base_url
            or os.environ.get("MINIMAX_BASE_URL")
            or "https://api.minimaxi.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MINIMAX_API_KEY") or ""
        self.prefer_harness = prefer_harness
        self.workspace = Path(workspace) if workspace else self.session_root / "ws" / self.session_id
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self._harness = None
        self._harness_error: Optional[str] = None
        self.backend = "minimax_direct"
        self.versions = load_versions_lock()
        self.message_log_path = self.session_root / f"{self.session_id}.messages.jsonl"
        self._write_msg_log({"event": "session_start", "role": role, "system": system_prompt})

        if prefer_harness:
            self._try_init_harness()

    def _try_init_harness(self) -> None:
        try:
            from deepseek_harness import DeepSeekHarness

            # Map MiniMax into Harness via OpenAI-compatible base_url/api_key.
            # provider stays deepseek-official route but endpoint is MiniMax.
            os.environ.setdefault("DEEPSEEK_API_KEY", self.api_key)
            os.environ.setdefault("DEEPSEEK_BASE_URL", self.base_url)
            os.environ.setdefault("DSH_MODEL", self.model)
            os.environ.setdefault("DSH_SYSTEM_PROMPT", self.system_prompt)

            self._harness = DeepSeekHarness(
                provider="deepseek-official",
                model=self.model,
                max_tokens=4096,
                cwd=str(self.workspace.resolve()),
                session_root=str(self.session_root.resolve()),
                base_url=self.base_url,
                api_key=self.api_key,
                env={
                    "DEEPSEEK_API_KEY": self.api_key,
                    "DEEPSEEK_BASE_URL": self.base_url,
                    "DSH_MODEL": self.model,
                    "DSH_SYSTEM_PROMPT": self.system_prompt,
                    "MINIMAX_API_KEY": self.api_key,
                    "MINIMAX_BASE_URL": self.base_url,
                    "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "sk-dummy"),
                },
            )
            self.backend = "harness"
        except Exception as e:
            self._harness = None
            self._harness_error = f"{type(e).__name__}: {e}"
            self.backend = "minimax_direct"

    def _write_msg_log(self, row: dict[str, Any]) -> None:
        row = {"ts": time.time(), "session_id": self.session_id, **row}
        with self.message_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run(self, user_text: str, *, max_tokens: int = 2048, temperature: float = 0.2) -> SessionTurnResult:
        self.messages.append({"role": "user", "content": user_text})
        self._write_msg_log({"event": "user", "content": user_text})

        if self._harness is not None:
            try:
                t0 = time.time()
                result = self._harness.run(user_text, session_id=self.session_id)
                text = str(getattr(result, "final_response", None) or "")
                events = list(getattr(result, "events", None) or [])
                finish = getattr(result, "finish_reason", None)
                if text.strip():
                    turn = SessionTurnResult(
                        session_id=self.session_id,
                        text=text,
                        backend="harness",
                        latency_s=time.time() - t0,
                        raw={"finish_reason": finish},
                        harness_events=events,
                    )
                    self.messages.append({"role": "assistant", "content": turn.text})
                    self._write_msg_log(
                        {
                            "event": "assistant",
                            "content": turn.text,
                            "backend": "harness",
                            "finish_reason": turn.raw.get("finish_reason"),
                        }
                    )
                    return turn
                # Empty harness response → fall through to MiniMax direct.
                self._harness_error = (
                    f"empty_harness_response finish_reason={finish!r}"
                )
                self._write_msg_log(
                    {
                        "event": "harness_empty_fallback",
                        "finish_reason": finish,
                        "n_events": len(events),
                    }
                )
            except Exception as e:
                # Fall back for this turn.
                self._harness_error = f"{type(e).__name__}: {e}"

        client = MiniMaxClient(
            api_key=self.api_key, base_url=self.base_url, model=self.model
        )
        chat = client.chat(
            self.messages, temperature=temperature, max_tokens=max_tokens
        )
        turn = SessionTurnResult(
            session_id=self.session_id,
            text=chat.text or "",
            backend="minimax_direct",
            latency_s=chat.latency_s,
            usage=chat.usage,
            raw={"finish_reason": chat.finish_reason},
            error=chat.error or self._harness_error,
        )
        self.messages.append({"role": "assistant", "content": turn.text})
        self._write_msg_log(
            {
                "event": "assistant",
                "content": turn.text,
                "backend": "minimax_direct",
                "usage": turn.usage,
                "error": turn.error,
            }
        )
        return turn

    def close(self) -> None:
        if self._harness is not None:
            try:
                self._harness.close()
            except Exception:
                pass
            self._harness = None


def make_main_session(session_root: str | Path, **kwargs: Any) -> AgentSession:
    return AgentSession(
        "main",
        system_prompt=MAIN_SYSTEM_PROMPT,
        session_root=session_root,
        **kwargs,
    )


def make_sub_session(session_root: str | Path, **kwargs: Any) -> AgentSession:
    return AgentSession(
        "sub",
        system_prompt=SUB_SYSTEM_PROMPT,
        session_root=session_root,
        **kwargs,
    )
