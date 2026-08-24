#!/usr/bin/env python3
"""Smoke: DeepSeek Harness + MiniMax via llm-pi-ai (provider=minimax)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.harness_sessions import AgentSession


def main() -> int:
    print("SMOKE_START", flush=True)
    session_root = ROOT / "trajectories/native_ma/sessions/smoke_harness_minimax"
    session_root.mkdir(parents=True, exist_ok=True)
    # Fail loud: do not silently fall back to MiniMax-direct on this smoke.
    sess = AgentSession(
        "smoke",
        system_prompt=(
            "You are a JSON-only smoke test agent. "
            "Do not call tools. Reply with ONLY this JSON object and nothing else:\n"
            '{"act_type":"ANSWER","answer":"harness-ok","budget":{"max_search_calls":0}}'
        ),
        session_root=session_root,
        prefer_harness=True,
        allow_direct_fallback=False,
    )
    print(
        "INIT",
        json.dumps(
            {
                "backend": sess.backend,
                "provider": sess.harness_provider,
                "model": sess.model,
                "cordis": str(sess.cordis_path),
                "harness_error": sess._harness_error,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if sess.backend != "harness":
        print("FAIL harness did not initialize", flush=True)
        return 1

    turn = sess.run(
        "Smoke check. Output the required ANSWER JSON only. Do not call tools."
    )
    sess.close()
    print(
        "TURN",
        json.dumps(
            {
                "backend": turn.backend,
                "latency_s": round(turn.latency_s, 3),
                "error": turn.error,
                "finish_reason": (turn.raw or {}).get("finish_reason"),
                "n_events": len(turn.harness_events or []),
                "text_preview": (turn.text or "")[:400],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if turn.backend != "harness" or not (turn.text or "").strip():
        print("FAIL expected non-empty harness response", flush=True)
        return 2
    print("SMOKE_HARNESS_MINIMAX_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
