"""Harness episode runtime: Main (tool-free) + Sub (BM25 search tool).

Main keeps a persistent planner session on the tool-free MiniMax cordis.
Each SPAWN gets a fresh Sub session on the Sub cordis, where Harness owns the
``search`` tool loop against the local BM25 HTTP sidecar.

SPAWN itself remains Python-owned (not Harness ``tool-subagent``).
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from native_ma.bm25_http_server import BM25HttpServer
from native_ma.harness_sessions import (
    AgentSession,
    BM25_SEARCH_PLUGIN,
    DEFAULT_CORDIS,
    DEFAULT_PROVIDER,
    SUB_CORDIS,
)
from native_ma.progress import Progress
from native_ma.protocol import MAIN_SYSTEM_PROMPT, SUB_SYSTEM_PROMPT_TOOLS


class HarnessEpisodeRuntime:
    """Shared Harness spine for one native-MA episode."""

    def __init__(
        self,
        session_root: str | Path,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        harness_provider: str | None = None,
        cordis_path: str | Path | None = None,
        sub_cordis_path: str | Path | None = None,
        allow_direct_fallback: bool = True,
        progress: Progress | None = None,
        index_path: str | Path = "indexes/bm25",
        bm25_k: int = 5,
        bm25_snippet_max_tokens: int = 512,
        bm25_log_path: str | Path | None = None,
        bm25_bridge: Any | None = None,
    ):
        self.session_root = Path(session_root)
        self.session_root.mkdir(parents=True, exist_ok=True)
        self.model = model or os.environ.get("MINIMAX_MODEL") or "MiniMax-M3"
        self.base_url = (
            base_url
            or os.environ.get("MINIMAX_BASE_URL")
            or "https://api.minimaxi.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MINIMAX_API_KEY") or ""
        self.harness_provider = (
            harness_provider or os.environ.get("DSH_PROVIDER") or DEFAULT_PROVIDER
        )
        self.cordis_path = Path(
            cordis_path or os.environ.get("DSH_CORDIS_CONFIG") or DEFAULT_CORDIS
        )
        self.sub_cordis_path = Path(
            sub_cordis_path
            or os.environ.get("DSH_SUB_CORDIS_CONFIG")
            or SUB_CORDIS
        )
        self.allow_direct_fallback = allow_direct_fallback
        self.progress = progress or Progress(enabled=False)
        self.index_path = Path(index_path)
        self.bm25_k = int(bm25_k)
        self.bm25_snippet_max_tokens = int(bm25_snippet_max_tokens)
        self.bm25_log_path = Path(bm25_log_path) if bm25_log_path else None
        self._shared_bridge = bm25_bridge
        self._main_harness = None
        self._sub_harness = None
        self._sub_spawn_seq = 0
        self._bm25_server: BM25HttpServer | None = None

    def _resolved_sub_cordis(self) -> Path:
        """Materialize Sub cordis with absolute BM25 plugin path."""
        plugin = str(BM25_SEARCH_PLUGIN.resolve())
        raw = SUB_CORDIS.read_text(encoding="utf-8")
        if "PLACEHOLDER_BM25_PLUGIN_PATH" not in raw:
            # Already absolute / env-based; use as-is.
            return self.sub_cordis_path if self.sub_cordis_path.is_file() else SUB_CORDIS
        out = self.session_root / "cordis.minimax.sub.resolved.yml"
        out.write_text(
            raw.replace("PLACEHOLDER_BM25_PLUGIN_PATH", plugin),
            encoding="utf-8",
        )
        return out

    def _ensure_bm25_sidecar(self) -> str:
        if self._bm25_server is not None and self._bm25_server.base_url:
            return self._bm25_server.base_url
        self.progress.log("starting BM25 HTTP sidecar for Harness search tool …")
        server = BM25HttpServer(
            index_path=self.index_path,
            k=self.bm25_k,
            snippet_max_tokens=self.bm25_snippet_max_tokens,
            log_path=self.bm25_log_path,
            bridge=self._shared_bridge,
        )
        url = server.start()
        self._bm25_server = server
        os.environ["NATIVE_MA_BM25_URL"] = url
        os.environ["NATIVE_MA_BM25_PLUGIN"] = str(BM25_SEARCH_PLUGIN.resolve())
        os.environ.setdefault("DSH_PERMISSION_MODE", "danger-full-access")
        self.progress.log(f"BM25 sidecar ready at {url}")
        return url

    def _shared_kwargs(self) -> dict[str, Any]:
        return {
            "session_root": self.session_root,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "prefer_harness": True,
            "harness_provider": self.harness_provider,
            "allow_direct_fallback": self.allow_direct_fallback,
            "persistent_harness": True,
            "owns_harness": False,
            "progress": self.progress,
        }

    def _get_role_harness(self, role: str, system_prompt: str, cordis_path: Path):
        from native_ma.harness_sessions import _build_harness

        if role == "main":
            if self._main_harness is None:
                self._main_harness = _build_harness(
                    role=role,
                    system_prompt=system_prompt,
                    session_root=self.session_root,
                    model=self.model,
                    base_url=self.base_url,
                    api_key=self.api_key,
                    harness_provider=self.harness_provider,
                    cordis_path=cordis_path,
                )
            return self._main_harness
        # Sub needs sidecar before harness boot (plugin reads NATIVE_MA_BM25_URL).
        self._ensure_bm25_sidecar()
        cordis_path = self._resolved_sub_cordis()
        self.sub_cordis_path = cordis_path
        if self._sub_harness is None:
            self._sub_harness = _build_harness(
                role=role,
                system_prompt=system_prompt,
                session_root=self.session_root,
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
                harness_provider=self.harness_provider,
                cordis_path=cordis_path,
            )
            # Fail fast if local Cordis plugin / tools composition is broken.
            self._sub_harness.start()
        return self._sub_harness

    def create_main_session(self, *, session_id: str | None = None) -> AgentSession:
        harness = self._get_role_harness(
            "main", MAIN_SYSTEM_PROMPT, self.cordis_path
        )
        return AgentSession(
            "main",
            system_prompt=MAIN_SYSTEM_PROMPT,
            session_id=session_id or f"main-{uuid.uuid4().hex[:12]}",
            shared_harness=harness,
            harness_mode="spawn_b",
            cordis_path=self.cordis_path,
            **self._shared_kwargs(),
        )

    def spawn_sub_session(
        self, *, parent_session_id: str, subgoal: str | None = None
    ) -> AgentSession:
        self._sub_spawn_seq += 1
        harness = self._get_role_harness(
            "sub", SUB_SYSTEM_PROMPT_TOOLS, self.sub_cordis_path
        )
        session_id = f"sub-{uuid.uuid4().hex[:12]}"
        return AgentSession(
            "sub",
            system_prompt=SUB_SYSTEM_PROMPT_TOOLS,
            session_id=session_id,
            shared_harness=harness,
            parent_session_id=parent_session_id,
            spawn_seq=self._sub_spawn_seq,
            spawn_subgoal=subgoal,
            harness_mode="tool_search",
            cordis_path=self.sub_cordis_path,
            **self._shared_kwargs(),
        )

    @property
    def bm25_bridge(self):
        if self._bm25_server is None:
            self._ensure_bm25_sidecar()
        assert self._bm25_server is not None
        return self._bm25_server.bridge

    def set_search_budget(self, *, session_id: str, max_calls: int) -> dict[str, Any]:
        """Hard-cap BM25 ``search`` tool calls for the next Sub tool-loop."""
        self._ensure_bm25_sidecar()
        assert self._bm25_server is not None
        status = self._bm25_server.set_budget(session_id=session_id, max_calls=max_calls)
        self.progress.log(
            f"BM25 budget session={session_id} max_calls={status.get('max_calls')}"
        )
        return status

    def get_accepted_report(self) -> dict[str, Any] | None:
        """Return the last sidecar-accepted ``submit_report`` payload, if any."""
        if self._bm25_server is None:
            return None
        return self._bm25_server.get_accepted_report()

    def get_last_reject(self) -> dict[str, Any] | None:
        if self._bm25_server is None:
            return None
        return self._bm25_server.get_last_reject()

    def close(self) -> None:
        for attr in ("_main_harness", "_sub_harness"):
            harness = getattr(self, attr)
            if harness is not None:
                try:
                    harness.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._bm25_server is not None:
            try:
                self._bm25_server.stop()
            except Exception:
                pass
            self._bm25_server = None
