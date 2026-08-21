"""OpenAI-compatible MiniMax client for smoke + structured turns."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional


DEFAULT_BASE_URL = "https://api.minimaxi.com/v1"
DEFAULT_MODEL = "MiniMax-M3"


@dataclass
class ChatResult:
    text: str
    raw: dict[str, Any]
    usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    latency_s: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "usage": self.usage,
            "tool_calls": self.tool_calls,
            "finish_reason": self.finish_reason,
            "latency_s": self.latency_s,
            "error": self.error,
        }


class MiniMaxClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.api_key = api_key or os.environ.get("MINIMAX_API_KEY") or ""
        self.base_url = (
            base_url
            or os.environ.get("MINIMAX_BASE_URL")
            or DEFAULT_BASE_URL
        ).rstrip("/")
        self.model = model or os.environ.get("MINIMAX_MODEL") or DEFAULT_MODEL
        self.timeout_s = timeout_s
        if not self.api_key:
            raise RuntimeError("MINIMAX_API_KEY is not set")

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        rows = data.get("data") or data.get("models") or []
        out = []
        for m in rows:
            if isinstance(m, dict) and m.get("id"):
                out.append(str(m["id"]))
            elif isinstance(m, str):
                out.append(m)
        return out

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tool_choice: str | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        t0 = time.time()
        try:
            data = self._request("POST", "/chat/completions", body=body)
        except Exception as e:
            return ChatResult(
                text="",
                raw={},
                latency_s=time.time() - t0,
                error=f"{type(e).__name__}: {e}",
            )
        latency = time.time() - t0
        choices = data.get("choices") or []
        msg = (choices[0].get("message") if choices else {}) or {}
        text = msg.get("content") or ""
        if isinstance(text, list):
            # some providers return content parts
            text = "".join(
                str(p.get("text") if isinstance(p, dict) else p) for p in text
            )
        tool_calls = msg.get("tool_calls") or []
        usage = data.get("usage") or {}
        finish = ""
        if choices:
            finish = str(choices[0].get("finish_reason") or "")
        return ChatResult(
            text=str(text),
            raw=data,
            usage=dict(usage) if isinstance(usage, dict) else {},
            tool_calls=list(tool_calls) if isinstance(tool_calls, list) else [],
            finish_reason=finish,
            latency_s=latency,
        )

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if body is not None:
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {err_body[:800]}") from e
        return json.loads(raw) if raw else {}


SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Search the BrowseComp-Plus corpus. Returns top-k hits with "
            "docid, score, and snippet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"}
            },
            "required": ["query"],
        },
    },
}
