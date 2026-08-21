#!/usr/bin/env python3
"""Stage A: DeepSeek Harness session smoke with MiniMax endpoint."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.harness_sessions import AgentSession
from native_ma.versions_util import load_versions_lock


def main() -> int:
    versions = load_versions_lock()
    print("HARNESS_VERSIONS", json.dumps(versions, ensure_ascii=False))
    session_root = ROOT / "trajectories/native_ma/sessions/smoke_harness"
    session_root.mkdir(parents=True, exist_ok=True)
    sess = AgentSession(
        "smoke",
        system_prompt="Reply with exactly one word: HARNESS_OK",
        session_root=session_root,
        prefer_harness=True,
    )
    print("SESSION_BACKEND", sess.backend, "session_id", sess.session_id)
    if sess._harness_error:
        print("HARNESS_INIT_WARN", sess._harness_error)
    turn = sess.run("Say the required word.")
    print(
        "TURN",
        json.dumps(
            {
                "backend": turn.backend,
                "text": (turn.text or "")[:300],
                "error": turn.error,
                "latency_s": turn.latency_s,
                "usage": turn.usage,
            },
            ensure_ascii=False,
        ),
    )
    sess.close()

    # Confirm durable message log exists.
    if not sess.message_log_path.exists():
        print("HARNESS_SMOKE_FAIL missing message log")
        return 1
    n_lines = sum(1 for _ in sess.message_log_path.open())
    print("MESSAGE_LOG", str(sess.message_log_path), "n_lines", n_lines)

    # If harness session files exist under session_root, report them.
    harness_files = list(session_root.rglob("*.jsonl"))
    print("SESSION_JSONL_FILES", len(harness_files))

    if turn.error and turn.backend == "minimax_direct" and not turn.text:
        print("HARNESS_SMOKE_FAIL", turn.error)
        return 1
    if not (turn.text or "").strip():
        print("HARNESS_SMOKE_FAIL empty response")
        return 1

    print("HARNESS_SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
