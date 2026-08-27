"""Parse DeepSeek Harness ``session.jsonl.zstd`` into SFT-ready turn streams.

The on-disk format is an append-only event log. We prefer complete
``assistant/message`` / ``tool/result`` / ``user/message`` events over
streaming chunks.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


SUPERVISED_TOOL_NAMES = frozenset({"search", "submit_report"})


@dataclass
class DshSessionTrace:
    """One Harness session (Main or Sub) reconstructed for SFT."""

    session_id: str
    path: Path
    system: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    # Ordered chat-like messages with dsh-native content:
    # - role system/user/assistant/tool
    # - content: str | list[blocks]
    # - optional tool_call_id / name for tool role
    messages: list[dict[str, Any]] = field(default_factory=list)
    n_search: int = 0
    n_submit_report: int = 0
    submit_report_accepted: bool = False
    role_hint: str = ""  # "main" | "sub" | ""


def _read_zstd_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    try:
        raw = subprocess.check_output(
            ["zstd", "-dc", str(path)],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    events: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _text_from_content_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            parts.append(str(b.get("text") or ""))
        elif b.get("type") == "tool-result":
            # nested tool-result blocks sometimes wrap text
            inner = b.get("content")
            parts.append(_text_from_content_blocks(inner))
    return "".join(parts)


def _normalize_assistant_content(content: Any) -> list[dict[str, Any]]:
    """Keep text + tool-call blocks; drop empty text-only noise optionally later."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return []
    out: list[dict[str, Any]] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        bt = b.get("type")
        if bt == "text":
            out.append({"type": "text", "text": str(b.get("text") or "")})
        elif bt == "tool-call":
            args = b.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {}, ensure_ascii=False)
            out.append(
                {
                    "type": "tool-call",
                    "id": str(b.get("id") or ""),
                    "name": str(b.get("name") or ""),
                    "arguments": args,
                }
            )
    return out


def _tool_result_payload(data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a compact tool-role message from tool/result event data."""
    msg = data.get("message") if isinstance(data.get("message"), dict) else {}
    source = msg.get("source") if isinstance(msg.get("source"), dict) else {}
    call_id = str(source.get("callId") or "")
    content = msg.get("content")
    text = ""
    name = ""
    if isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool-result":
                call_id = str(b.get("toolCallId") or call_id)
                text = _text_from_content_blocks(b.get("content"))
    if not text and isinstance(content, list):
        text = _text_from_content_blocks(content)
    if not call_id and not text:
        return None
    # Detect accept
    accepted = False
    try:
        parsed = json.loads(text) if text.strip().startswith("{") else {}
        if isinstance(parsed, dict) and parsed.get("ok") is True:
            accepted = True
        if isinstance(parsed, dict) and parsed.get("tool") == "search":
            name = "search"
        if isinstance(parsed, dict) and (
            parsed.get("report") is not None or "answer_or_finding" in str(parsed)
        ):
            name = name or "submit_report"
    except json.JSONDecodeError:
        if "report accepted" in text.lower() or '"ok": true' in text.lower():
            accepted = True
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": text,
        "_submit_accepted": accepted,
    }


def parse_session_zstd(path: Path | str) -> DshSessionTrace | None:
    path = Path(path)
    events = _read_zstd_jsonl(path)
    if not events:
        return None

    session_id = ""
    for e in events:
        if e.get("type") == "session":
            session_id = str((e.get("id") or ""))
            break
    if not session_id:
        # folder name often is the session id
        session_id = path.parent.name

    role_hint = ""
    if session_id.startswith("sub-") or "/sub-" in str(path) or "ws-sub" in str(path):
        role_hint = "sub"
    elif session_id.startswith("main-") or "ws-main" in str(path):
        role_hint = "main"

    system = ""
    tools: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    n_search = 0
    n_submit = 0
    submit_ok = False

    for e in events:
        et = e.get("type")
        data = e.get("data") if isinstance(e.get("data"), dict) else {}

        if et == "request/header":
            header = data.get("header") if isinstance(data.get("header"), dict) else {}
            system = str(header.get("system") or system)
            raw_tools = header.get("tools") or []
            if isinstance(raw_tools, list):
                tools = [t for t in raw_tools if isinstance(t, dict)]

        elif et == "user/message":
            content = data.get("content")
            text = _text_from_content_blocks(content)
            if text.strip():
                messages.append({"role": "user", "content": text})

        elif et == "assistant/message":
            msg = data.get("message") if isinstance(data.get("message"), dict) else {}
            blocks = _normalize_assistant_content(msg.get("content"))
            if not blocks:
                continue
            for b in blocks:
                if b.get("type") == "tool-call":
                    name = str(b.get("name") or "")
                    if name == "search":
                        n_search += 1
                    elif name == "submit_report":
                        n_submit += 1
            messages.append({"role": "assistant", "content": blocks})

        elif et == "tool/result":
            tool_msg = _tool_result_payload(data)
            if tool_msg is None:
                continue
            if tool_msg.pop("_submit_accepted", False):
                submit_ok = True
            messages.append(tool_msg)

    if not messages:
        return None

    return DshSessionTrace(
        session_id=session_id,
        path=path,
        system=system,
        tools=tools,
        messages=messages,
        n_search=n_search,
        n_submit_report=n_submit,
        submit_report_accepted=submit_ok,
        role_hint=role_hint,
    )


def find_session_zstd(
    traj_dir: Path | str,
    episode_id: str,
    *,
    role: str | None = None,
) -> list[Path]:
    """Locate ``session.jsonl.zstd`` files under ``traj_dir/sessions/<episode_id>``."""
    traj_dir = Path(traj_dir)
    root = traj_dir / "sessions" / str(episode_id)
    if not root.is_dir():
        # also allow sessions nested directly
        alt = traj_dir / "sessions"
        if alt.is_dir():
            root = alt / str(episode_id)
    if not root.is_dir():
        return []
    paths = sorted(root.rglob("session.jsonl.zstd"))
    if role == "sub":
        paths = [
            p
            for p in paths
            if "ws-sub" in str(p) or "/sub-" in str(p) or p.parent.name.startswith("sub-")
        ]
    elif role == "main":
        paths = [
            p
            for p in paths
            if "ws-main" in str(p)
            or p.parent.name.startswith("main-")
            or "/main-" in str(p)
        ]
    return paths


def iter_episode_traces(
    traj_dir: Path | str,
    episode_id: str,
) -> Iterator[DshSessionTrace]:
    for path in find_session_zstd(traj_dir, episode_id):
        tr = parse_session_zstd(path)
        if tr is not None:
            yield tr


def tools_snapshot(tools: list[dict[str, Any]], *, max_tools: int = 12) -> list[dict[str, Any]]:
    """Compact tools list for SFT metadata (name + short description)."""
    out: list[dict[str, Any]] = []
    for t in tools[:max_tools]:
        out.append(
            {
                "name": t.get("name"),
                "description": str(t.get("description") or "")[:200],
            }
        )
    return out


def has_supervised_tool_target(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if (
                isinstance(b, dict)
                and b.get("type") == "tool-call"
                and str(b.get("name") or "") in SUPERVISED_TOOL_NAMES
            ):
                return True
    return False
