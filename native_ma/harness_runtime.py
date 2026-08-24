"""Harness episode runtime: shared spine + programmatic Sub spawn (Plan B).

One DeepSeek Harness subprocess per role (Main / Sub) per episode. Main keeps a
persistent session_id across planner turns; each SPAWN gets a fresh Sub session
on the Sub harness (spawn semantics without the model-facing ``subagent`` tool).

BM25 search stays in Python (``BM25Bridge``); only LLM session lifecycle moves
onto Harness.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from native_ma.harness_sessions import AgentSession, DEFAULT_PROVIDER, SPAWN_CORDIS
from native_ma.protocol import MAIN_SYSTEM_PROMPT, SUB_SYSTEM_PROMPT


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
        allow_direct_fallback: bool = True,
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
            cordis_path or os.environ.get("DSH_CORDIS_CONFIG") or SPAWN_CORDIS
        )
        self.allow_direct_fallback = allow_direct_fallback
        self._main_harness = None
        self._sub_harness = None
        self._sub_spawn_seq = 0

    def _shared_kwargs(self) -> dict[str, Any]:
        return {
            "session_root": self.session_root,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "prefer_harness": True,
            "harness_provider": self.harness_provider,
            "cordis_path": self.cordis_path,
            "allow_direct_fallback": self.allow_direct_fallback,
            "persistent_harness": True,
            "owns_harness": False,
        }

    def _get_role_harness(self, role: str, system_prompt: str):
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
                    cordis_path=self.cordis_path,
                )
            return self._main_harness
        if self._sub_harness is None:
            self._sub_harness = _build_harness(
                role=role,
                system_prompt=system_prompt,
                session_root=self.session_root,
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
                harness_provider=self.harness_provider,
                cordis_path=self.cordis_path,
            )
        return self._sub_harness

    def create_main_session(self, *, session_id: str | None = None) -> AgentSession:
        harness = self._get_role_harness("main", MAIN_SYSTEM_PROMPT)
        return AgentSession(
            "main",
            system_prompt=MAIN_SYSTEM_PROMPT,
            session_id=session_id or f"main-{uuid.uuid4().hex[:12]}",
            shared_harness=harness,
            harness_mode="spawn_b",
            **self._shared_kwargs(),
        )

    def spawn_sub_session(
        self, *, parent_session_id: str, subgoal: str | None = None
    ) -> AgentSession:
        self._sub_spawn_seq += 1
        harness = self._get_role_harness("sub", SUB_SYSTEM_PROMPT)
        session_id = f"sub-{uuid.uuid4().hex[:12]}"
        return AgentSession(
            "sub",
            system_prompt=SUB_SYSTEM_PROMPT,
            session_id=session_id,
            shared_harness=harness,
            parent_session_id=parent_session_id,
            spawn_seq=self._sub_spawn_seq,
            spawn_subgoal=subgoal,
            harness_mode="spawn_b",
            **self._shared_kwargs(),
        )

    def close(self) -> None:
        for attr in ("_main_harness", "_sub_harness"):
            harness = getattr(self, attr)
            if harness is not None:
                try:
                    harness.close()
                except Exception:
                    pass
                setattr(self, attr, None)
