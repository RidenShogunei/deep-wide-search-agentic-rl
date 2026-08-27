#!/usr/bin/env python3
"""Smoke: Harness Sub cordis + BM25 ``search`` tool via local Cordis plugin."""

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

from native_ma.bm25_bridge import BM25Bridge
from native_ma.harness_runtime import HarnessEpisodeRuntime
from native_ma.harness_sessions import BM25_SEARCH_PLUGIN, SUB_CORDIS


def main() -> int:
    print("SMOKE_SEARCH_TOOL_START", flush=True)
    if not os.environ.get("MINIMAX_API_KEY"):
        print("SKIP no MINIMAX_API_KEY", flush=True)
        return 0
    if not SUB_CORDIS.is_file():
        print(f"FAIL missing cordis: {SUB_CORDIS}", flush=True)
        return 1
    if not BM25_SEARCH_PLUGIN.is_file():
        print(f"FAIL missing plugin: {BM25_SEARCH_PLUGIN}", flush=True)
        return 1

    session_root = ROOT / "trajectories/native_ma/sessions/smoke_search_tool"
    session_root.mkdir(parents=True, exist_ok=True)
    index = ROOT / "indexes/bm25"
    bridge = BM25Bridge.from_index(index, k=5, snippet_max_tokens=512)

    rt = HarnessEpisodeRuntime(
        session_root,
        model=os.environ.get("MINIMAX_MODEL") or "MiniMax-M3",
        allow_direct_fallback=False,
        index_path=index,
        bm25_bridge=bridge,
    )
    try:
        # Force sidecar + sub harness boot.
        url = rt._ensure_bm25_sidecar()
        print("SIDECAR", url, flush=True)
        # Health check
        import urllib.request

        with urllib.request.urlopen(f"{url}/health", timeout=10) as resp:
            print("HEALTH", resp.read().decode(), flush=True)

        sub = rt.spawn_sub_session(parent_session_id="smoke-main", subgoal="smoke")
        print(
            "SUB_SESSION",
            json.dumps(
                {
                    "session_id": sub.session_id,
                    "backend": sub.backend,
                    "harness_mode": sub.harness_mode,
                    "cordis": str(SUB_CORDIS),
                    "plugin": str(BM25_SEARCH_PLUGIN),
                    "harness_error": sub._harness_error,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if sub.backend != "harness":
            print("FAIL sub did not init harness", flush=True)
            return 2

        rt.set_search_budget(session_id=sub.session_id, max_calls=2)
        prompt = (
            "Use the search tool exactly once with query: "
            '"graphic designer Malaria Consortium Ogilvy WHO".\n'
            "Then call submit_report with answer_or_finding and evidence quotes "
            "copied VERBATIM from the search snippets (claims required)."
        )
        t0 = time.time()
        turn = sub.run(prompt)
        elapsed = time.time() - t0
        n_calls = len(bridge.calls)
        accepted = rt.get_accepted_report()
        stderr_tail = []
        try:
            stderr_tail = list(sub._harness.client._stderr_lines)[-30:]
        except Exception:
            pass
        print(
            "TURN",
            json.dumps(
                {
                    "elapsed_s": round(elapsed, 2),
                    "finish": (turn.raw or {}).get("finish_reason"),
                    "n_events": len(turn.harness_events or []),
                    "n_bm25_calls": n_calls,
                    "accepted_report": bool(accepted),
                    "finding": (accepted or {}).get("answer_or_finding"),
                    "error": turn.error,
                    "text_preview": (turn.text or "")[:500],
                    "queries": [c.query_sent for c in bridge.calls],
                    "stderr_tail": stderr_tail,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if turn.error:
            print("FAIL harness error", turn.error, flush=True)
            return 3
        if n_calls < 1:
            print("WARN no BM25 calls observed (model may have skipped tool)", flush=True)
            print("SMOKE_SEARCH_TOOL_PARTIAL", flush=True)
            return 0
        if accepted is None:
            # One soft nudge matching runner behavior
            turn2 = sub.run(
                "Call submit_report now with verbatim snippet quotes and a "
                "short answer_or_finding that appears in those snippets."
            )
            accepted = rt.get_accepted_report()
            print(
                "NUDGE",
                json.dumps(
                    {
                        "accepted_report": bool(accepted),
                        "finding": (accepted or {}).get("answer_or_finding"),
                        "error": turn2.error,
                        "text_preview": (turn2.text or "")[:300],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if accepted is None:
            print("WARN search ok but submit_report not accepted", flush=True)
            print("SMOKE_SEARCH_TOOL_PARTIAL", flush=True)
            return 0
        print("SMOKE_SEARCH_TOOL_OK", flush=True)
        return 0
    except Exception as e:
        print("FAIL", f"{type(e).__name__}: {e}", flush=True)
        return 4
    finally:
        try:
            rt.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
