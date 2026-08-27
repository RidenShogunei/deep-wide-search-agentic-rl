"""DeepSeek Harness session helpers for Main/Sub agents."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from native_ma.minimax_client import MiniMaxClient
from native_ma.progress import Progress
from native_ma.protocol import MAIN_SYSTEM_PROMPT, SUB_SYSTEM_PROMPT, strip_think_blocks
from native_ma.versions_util import load_versions_lock

HARNESS_CONFIG_DIR = Path(__file__).resolve().parent / "harness_config"
DEFAULT_CORDIS = HARNESS_CONFIG_DIR / "cordis.minimax.yml"
SUB_CORDIS = HARNESS_CONFIG_DIR / "cordis.minimax.sub.yml"
SPAWN_CORDIS = HARNESS_CONFIG_DIR / "cordis.minimax.spawn.yml"
DEFAULT_SETTINGS = HARNESS_CONFIG_DIR / "settings.minimax.yaml"
BM25_SEARCH_PLUGIN = (
    Path(__file__).resolve().parent / "harness_plugins" / "bm25_search" / "index.js"
)
DEFAULT_PROVIDER = "minimax"

_JSON_RETRY_MSG = (
    "Your last reply contained only reasoning with no JSON. "
    "Output ONLY one JSON object (no thinking tags, no markdown fences): "
    '{"known_facts":[],"information_gap":"...","search_intent":"...",'
    '"query":"...","next_action":"SEARCH"} '
    "or include result_assessment and next_action=REPORT after a tool result."
)


def _build_harness(
    *,
    role: str,
    system_prompt: str,
    session_root: Path,
    model: str,
    base_url: str,
    api_key: str,
    harness_provider: str,
    cordis_path: Path,
    workspace: Path | None = None,
):
    from deepseek_harness import DeepSeekHarness, DeepSeekHarnessConfig

    if not api_key:
        raise RuntimeError("MINIMAX_API_KEY is required for Harness MiniMax")
    if not cordis_path.is_file():
        raise FileNotFoundError(f"cordis not found: {cordis_path}")

    dsh_home = session_root / "dsh_home"
    dsh_home.mkdir(parents=True, exist_ok=True)
    settings_dst = dsh_home / "settings.yaml"
    if DEFAULT_SETTINGS.exists() and not settings_dst.exists():
        settings_dst.write_text(
            DEFAULT_SETTINGS.read_text(encoding="utf-8"), encoding="utf-8"
        )
    # Ensure headless permission preset exists (append if missing).
    try:
        cur = settings_dst.read_text(encoding="utf-8") if settings_dst.exists() else ""
        if "defaultPreset:" not in cur and "permission:" not in cur:
            with settings_dst.open("a", encoding="utf-8") as f:
                f.write("\npermission:\n  defaultPreset: danger-full-access\n")
    except OSError:
        pass

    ws = workspace or (session_root / "ws" / role)
    ws.mkdir(parents=True, exist_ok=True)
    # Headless tool runs must not block on interactive approval.
    permission_mode = (
        os.environ.get("DSH_PERMISSION_MODE") or "danger-full-access"
    ).strip()
    env = {
        "DSH_HOME": str(dsh_home.resolve()),
        "DSH_MODEL": model,
        "DSH_SYSTEM_PROMPT": system_prompt,
        "DSH_PROVIDER": harness_provider,
        "DSH_PERMISSION_MODE": permission_mode,
        "MINIMAX_API_KEY": api_key,
        "MINIMAX_BASE_URL": base_url,
        "MINIMAX_MODEL": model,
        "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "sk-dummy"),
    }
    # Sub cordis resolves the local BM25 search plugin + sidecar URL via env.
    if os.environ.get("NATIVE_MA_BM25_URL"):
        env["NATIVE_MA_BM25_URL"] = os.environ["NATIVE_MA_BM25_URL"]
    plugin_path = os.environ.get("NATIVE_MA_BM25_PLUGIN") or str(
        BM25_SEARCH_PLUGIN.resolve()
    )
    if Path(plugin_path).is_file():
        env["NATIVE_MA_BM25_PLUGIN"] = plugin_path
    # Longer timeout when Sub may multi-hop tools inside one harness.run().
    default_timeout = "600" if "sub" in cordis_path.name else "120"
    config = DeepSeekHarnessConfig(
        provider=harness_provider,
        model=model,
        max_tokens=4096,
        cwd=str(ws.resolve()),
        session_root=str(session_root.resolve()),
        cordis=str(cordis_path.resolve()),
        env=env,
        request_timeout_seconds=float(
            os.environ.get("DSH_REQUEST_TIMEOUT_SECONDS") or default_timeout
        ),
    )
    return DeepSeekHarness(config)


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


class AgentSession:
    """Isolated agent session (Main or Sub).

    Prefers DeepSeek Harness with MiniMax via ``llm-pi-ai`` (provider=minimax).
    Falls back to MiniMax direct chat on empty/error responses while keeping a
    unique session_id and durable message log so Main/Sub never share context.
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
        harness_provider: str | None = None,
        cordis_path: str | Path | None = None,
        allow_direct_fallback: bool = True,
        shared_harness: Any | None = None,
        persistent_harness: bool = False,
        owns_harness: bool = True,
        parent_session_id: str | None = None,
        spawn_seq: int | None = None,
        spawn_subgoal: str | None = None,
        harness_mode: str = "direct",
        progress: Progress | None = None,
    ):
        self.role = role
        self.system_prompt = system_prompt
        self.session_id = session_id or f"{role}-{uuid.uuid4().hex[:12]}"
        self.parent_session_id = parent_session_id
        self.spawn_seq = spawn_seq
        self.spawn_subgoal = spawn_subgoal
        self.harness_mode = harness_mode
        self.persistent_harness = persistent_harness
        self.owns_harness = owns_harness
        self.progress = progress or Progress(enabled=False)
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
        self.harness_provider = (
            harness_provider
            or os.environ.get("DSH_PROVIDER")
            or DEFAULT_PROVIDER
        )
        self.cordis_path = Path(
            cordis_path
            or os.environ.get("DSH_CORDIS_CONFIG")
            or DEFAULT_CORDIS
        )
        self.allow_direct_fallback = allow_direct_fallback
        self.workspace = (
            Path(workspace) if workspace else self.session_root / "ws" / self.session_id
        )
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self._harness = None
        self._harness_error: Optional[str] = None
        self.backend = "minimax_direct"
        self.versions = load_versions_lock()
        self.message_log_path = self.session_root / f"{self.session_id}.messages.jsonl"
        self._turn_seq = 0
        self._harness_epoch = 0
        self._write_msg_log(
            {
                "event": "session_start",
                "role": role,
                "system": system_prompt,
                "prefer_harness": prefer_harness,
                "harness_provider": self.harness_provider,
                "cordis_path": str(self.cordis_path),
                "harness_mode": self.harness_mode,
                "persistent_harness": self.persistent_harness,
                "parent_session_id": self.parent_session_id,
                "spawn_seq": self.spawn_seq,
            }
        )

        if shared_harness is not None:
            self._harness = shared_harness
            self.backend = "harness"
            self._write_msg_log(
                {
                    "event": "harness_shared",
                    "harness_mode": self.harness_mode,
                    "parent_session_id": self.parent_session_id,
                }
            )
        elif prefer_harness:
            self._try_init_harness()

    def _prepare_dsh_home(self) -> Path:
        """Project-local DSH_HOME with MiniMax settings overlay (no secrets)."""
        dsh_home = self.session_root / "dsh_home"
        dsh_home.mkdir(parents=True, exist_ok=True)
        settings_dst = dsh_home / "settings.yaml"
        if DEFAULT_SETTINGS.exists() and not settings_dst.exists():
            settings_dst.write_text(
                DEFAULT_SETTINGS.read_text(encoding="utf-8"), encoding="utf-8"
            )
        return dsh_home

    def _try_init_harness(self) -> None:
        try:
            dsh_home = self._prepare_dsh_home()
            self._harness = _build_harness(
                role=self.role,
                system_prompt=self.system_prompt,
                session_root=self.session_root,
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
                harness_provider=self.harness_provider,
                cordis_path=self.cordis_path,
                workspace=self.workspace,
            )
            self.backend = "harness"
            self._write_msg_log(
                {
                    "event": "harness_init",
                    "provider": self.harness_provider,
                    "model": self.model,
                    "cordis": str(self.cordis_path),
                    "dsh_home": str(dsh_home),
                }
            )
        except Exception as e:
            self._harness = None
            self._harness_error = f"{type(e).__name__}: {e}"
            self.backend = "minimax_direct"
            self._write_msg_log(
                {"event": "harness_init_failed", "error": self._harness_error}
            )

    def _write_msg_log(self, row: dict[str, Any]) -> None:
        row = {"ts": time.time(), "session_id": self.session_id, **row}
        with self.message_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _visible_assistant_text(raw: str) -> str:
        """Drop MiniMax CoT blocks; only JSON / final spans go into history."""
        return strip_think_blocks(raw or "")

    @staticmethod
    def _needs_json_retry(raw: str, visible: str) -> bool:
        """True when model responded but strip removed everything (think-only)."""
        return bool((raw or "").strip()) and not (visible or "").strip()

    def _harness_session_id(self) -> str:
        if not self.persistent_harness:
            return f"{self.session_id}--t{self._turn_seq}"
        if self._harness_epoch <= 0:
            return self.session_id
        return f"{self.session_id}--r{self._harness_epoch}"

    def reset_conversation(self, *, reason: str = "") -> str:
        """Drop in-session LLM history; next harness turn uses a fresh session epoch."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._harness_epoch += 1
        harness_sid = self._harness_session_id()
        self._write_msg_log(
            {
                "event": "conversation_reset",
                "reason": reason,
                "harness_epoch": self._harness_epoch,
                "harness_session_id": harness_sid,
            }
        )
        return harness_sid

    def _harness_invoke(self, user_text: str) -> tuple[str, list[Any], Any, str]:
        self._turn_seq += 1
        harness_sid = self._harness_session_id()
        self.progress.log(
            f"[{self.role}] harness.run session={harness_sid} …"
        )

        def _on_notification(notification: Any) -> None:
            try:
                method = getattr(notification, "method", None)
                payload = getattr(notification, "payload", None) or {}
                if method != "session.event":
                    return
                event = payload.get("event")
                if isinstance(event, dict):
                    self.progress.harness_event(self.role, event)
            except Exception:
                return

        result = self._harness.run(
            user_text,
            session_id=harness_sid,
            on_notification=_on_notification,
        )
        raw_text = str(getattr(result, "final_response", None) or "")
        events = list(getattr(result, "events", None) or [])
        finish = getattr(result, "finish_reason", None)
        return raw_text, events, finish, harness_sid

    def _log_and_queue_json_retry(self) -> None:
        self._write_msg_log(
            {"event": "assistant_json_retry", "reason": "think_only_after_strip"}
        )
        self.messages.append({"role": "user", "content": _JSON_RETRY_MSG})
        self._write_msg_log(
            {"event": "user", "content": _JSON_RETRY_MSG, "json_retry": True}
        )

    def _record_assistant_turn(
        self,
        *,
        visible: str,
        raw: str,
        backend: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.messages.append({"role": "assistant", "content": visible})
        log_row: dict[str, Any] = {
            "event": "assistant",
            "content": visible,
            "backend": backend,
        }
        if raw != visible:
            log_row["content_raw_len"] = len(raw)
            log_row["think_only"] = not visible.strip()
        if extra:
            log_row.update(extra)
        self._write_msg_log(log_row)

    def run(
        self, user_text: str, *, max_tokens: int = 2048, temperature: float = 0.2
    ) -> SessionTurnResult:
        self.messages.append({"role": "user", "content": user_text})
        self._write_msg_log({"event": "user", "content": user_text})

        if self._harness is not None:
            try:
                t0 = time.time()
                raw_text, events, finish, harness_sid = self._harness_invoke(user_text)
                visible = self._visible_assistant_text(raw_text)
                json_retried = False
                if (
                    self.harness_mode != "tool_search"
                    and self._needs_json_retry(raw_text, visible)
                ):
                    self._log_and_queue_json_retry()
                    raw_text, events, finish, harness_sid = self._harness_invoke(
                        _JSON_RETRY_MSG
                    )
                    visible = self._visible_assistant_text(raw_text)
                    json_retried = True
                elif (
                    self.harness_mode == "tool_search"
                    and self._needs_json_retry(raw_text, visible)
                ):
                    # Tool-loop path: ask for REPORT JSON, not fake SEARCH JSON.
                    report_retry = (
                        "Your last reply had no final answer text. "
                        "If you still need evidence, call the search tool. "
                        "Otherwise output ONLY the REPORT JSON object."
                    )
                    self.messages.append({"role": "user", "content": report_retry})
                    self._write_msg_log(
                        {
                            "event": "user",
                            "content": report_retry,
                            "json_retry": True,
                            "mode": "tool_search",
                        }
                    )
                    raw_text, events, finish, harness_sid = self._harness_invoke(
                        report_retry
                    )
                    visible = self._visible_assistant_text(raw_text)
                    json_retried = True
                if raw_text.strip():
                    turn = SessionTurnResult(
                        session_id=self.session_id,
                        text=visible,
                        backend="harness",
                        latency_s=time.time() - t0,
                        raw={
                            "finish_reason": finish,
                            "harness_session_id": harness_sid,
                            "text_raw": raw_text if raw_text != visible else None,
                            "json_retry": json_retried,
                        },
                        harness_events=events,
                    )
                    self._record_assistant_turn(
                        visible=visible,
                        raw=raw_text,
                        backend="harness",
                        extra={
                            "finish_reason": finish,
                            "harness_session_id": harness_sid,
                            "n_events": len(events),
                            "json_retry": json_retried,
                        },
                    )
                    return turn
                # Empty harness response → optional MiniMax-direct fallback.
                self._harness_error = (
                    f"empty_harness_response finish_reason={finish!r}"
                )
                self._write_msg_log(
                    {
                        "event": "harness_empty_fallback",
                        "finish_reason": finish,
                        "n_events": len(events),
                        "allow_direct_fallback": self.allow_direct_fallback,
                    }
                )
                if not self.allow_direct_fallback:
                    turn = SessionTurnResult(
                        session_id=self.session_id,
                        text="",
                        backend="harness",
                        latency_s=time.time() - t0,
                        raw={
                            "finish_reason": finish,
                            "harness_session_id": harness_sid,
                        },
                        error=self._harness_error,
                        harness_events=events,
                    )
                    self._record_assistant_turn(
                        visible="",
                        raw="",
                        backend="harness",
                        extra={"error": turn.error},
                    )
                    return turn
            except Exception as e:
                self._harness_error = f"{type(e).__name__}: {e}"
                self._write_msg_log(
                    {"event": "harness_run_error", "error": self._harness_error}
                )
                if not self.allow_direct_fallback:
                    turn = SessionTurnResult(
                        session_id=self.session_id,
                        text="",
                        backend="harness",
                        error=self._harness_error,
                    )
                    return turn

        client = MiniMaxClient(
            api_key=self.api_key, base_url=self.base_url, model=self.model
        )
        chat = client.chat(
            self.messages, temperature=temperature, max_tokens=max_tokens
        )
        raw_text = chat.text or ""
        visible = self._visible_assistant_text(raw_text)
        json_retried = False
        if self._needs_json_retry(raw_text, visible):
            self._log_and_queue_json_retry()
            chat = client.chat(
                self.messages, temperature=temperature, max_tokens=max_tokens
            )
            raw_text = chat.text or ""
            visible = self._visible_assistant_text(raw_text)
            json_retried = True
        turn = SessionTurnResult(
            session_id=self.session_id,
            text=visible,
            backend="minimax_direct",
            latency_s=chat.latency_s,
            usage=chat.usage,
            raw={
                "finish_reason": chat.finish_reason,
                "text_raw": raw_text if raw_text != visible else None,
                "json_retry": json_retried,
            },
            error=chat.error or self._harness_error,
        )
        self._record_assistant_turn(
            visible=visible,
            raw=raw_text,
            backend="minimax_direct",
            extra={
                "usage": turn.usage,
                "error": turn.error,
                "json_retry": json_retried,
            },
        )
        return turn

    def close(self) -> None:
        self._write_msg_log({"event": "session_close", "harness_mode": self.harness_mode})
        if self._harness is not None and self.owns_harness:
            try:
                self._harness.close()
            except Exception:
                pass
            self._harness = None
        elif self._harness is not None:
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
