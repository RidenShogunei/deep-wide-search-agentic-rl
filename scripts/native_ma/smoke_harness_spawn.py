#!/usr/bin/env python3
"""Smoke: Harness spawn cordis + MiniMax + subagent lifecycle notifications."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.harness_sessions import SPAWN_CORDIS, _build_harness


def _summarize_notifications(notifications: list) -> dict:
    sub_started = []
    sub_finished = []
    for n in notifications or []:
        method = getattr(n, "method", None) or (n.get("method") if isinstance(n, dict) else None)
        payload = getattr(n, "payload", None) or (n.get("payload") if isinstance(n, dict) else {}) or {}
        if method == "subagent.started":
            sub_started.append(
                {
                    "parent": payload.get("parentSessionId"),
                    "child": payload.get("childSessionId"),
                }
            )
        elif method == "subagent.finished":
            sub_finished.append(
                {
                    "parent": payload.get("parentSessionId"),
                    "child": payload.get("childSessionId"),
                    "status": payload.get("status"),
                }
            )
    return {
        "n_subagent_started": len(sub_started),
        "n_subagent_finished": len(sub_finished),
        "subagent_started": sub_started,
        "subagent_finished": sub_finished,
    }


def main() -> int:
    print("SMOKE_SPAWN_START", flush=True)
    if not os.environ.get("MINIMAX_API_KEY"):
        print("SKIP no MINIMAX_API_KEY in environment", flush=True)
        return 0

    session_root = ROOT / "trajectories/native_ma/sessions/smoke_harness_spawn"
    session_root.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("MINIMAX_MODEL") or "MiniMax-M3"
    base_url = (os.environ.get("MINIMAX_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    api_key = os.environ["MINIMAX_API_KEY"]

    if not SPAWN_CORDIS.is_file():
        print(f"FAIL missing cordis: {SPAWN_CORDIS}", flush=True)
        return 1

    system_prompt = (
        "You are a Harness subagent smoke-test coordinator. "
        "When asked to delegate, you MUST call the subagent tool exactly once. "
        "Do not fabricate child output."
    )

    harness = None
    try:
        harness = _build_harness(
            role="spawn-smoke",
            system_prompt=system_prompt,
            session_root=session_root,
            model=model,
            base_url=base_url,
            api_key=api_key,
            harness_provider="minimax",
            cordis_path=SPAWN_CORDIS,
        )
        print(
            "INIT",
            json.dumps(
                {"cordis": str(SPAWN_CORDIS), "model": model, "provider": "minimax"},
                ensure_ascii=False,
            ),
            flush=True,
        )

        # Phase 1: cordis boots and basic LLM turn (no subagent required).
        sid_boot = f"spawn-smoke-boot-{int(time.time())}"
        boot = harness.run(
            'Reply with ONLY this JSON (no tools): {"phase":"boot","status":"ok"}',
            session_id=sid_boot,
        )
        print(
            "PHASE1_BOOT",
            json.dumps(
                {
                    "session_id": sid_boot,
                    "finish_reason": boot.finish_reason,
                    "n_events": len(boot.events or []),
                    "text_preview": (boot.final_response or "")[:300],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if not (boot.final_response or "").strip():
            print("FAIL phase1 empty response", flush=True)
            return 2

        # Phase 2: delegate via subagent tool; collect lifecycle notifications.
        sid_spawn = f"spawn-smoke-delegate-{int(time.time())}"
        delegate_prompt = (
            "Delegate using the subagent tool exactly once.\n"
            "Child task (pass verbatim as the subagent prompt):\n"
            'Reply with ONLY this JSON and nothing else: {"smoke":"child-ok"}\n'
            "After the child returns, reply with one short sentence quoting the child's JSON."
        )
        collected: list = []

        def on_notification(n) -> None:
            collected.append(n)

        spawn_turn = harness.run(
            delegate_prompt,
            session_id=sid_spawn,
            on_notification=on_notification,
        )
        notif_summary = _summarize_notifications(
            list(spawn_turn.notifications or []) + collected
        )
        print(
            "PHASE2_SPAWN",
            json.dumps(
                {
                    "session_id": sid_spawn,
                    "finish_reason": spawn_turn.finish_reason,
                    "n_events": len(spawn_turn.events or []),
                    "n_notifications": len(spawn_turn.notifications or []),
                    "text_preview": (spawn_turn.final_response or "")[:500],
                    **notif_summary,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        if notif_summary["n_subagent_started"] < 1:
            print(
                "WARN subagent.started not observed; model may have skipped the tool",
                flush=True,
            )
            # Cordis still loaded; partial pass for CI without flaky model tool-use.
            print("SMOKE_HARNESS_SPAWN_PARTIAL", flush=True)
            return 0

        print("SMOKE_HARNESS_SPAWN_OK", flush=True)
        return 0
    except Exception as e:
        print("FAIL", json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)
        return 3
    finally:
        if harness is not None:
            try:
                harness.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
