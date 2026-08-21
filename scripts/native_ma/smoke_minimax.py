#!/usr/bin/env python3
"""Stage A: MiniMax chat + system prompt + tool-calling smoke."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.minimax_client import SEARCH_TOOL_SCHEMA, MiniMaxClient


def main() -> int:
    client = MiniMaxClient()
    print("MINIMAX_SMOKE base=", client.base_url)
    print("MINIMAX_SMOKE model=", client.model)
    print("MINIMAX_SMOKE key_prefix=", (client.api_key[:8] + "...") if client.api_key else "MISSING")

    models = client.list_models()
    print("MINIMAX_SMOKE models_sample=", models[:8])
    if client.model not in models and models:
        print("MINIMAX_SMOKE WARN model not in /models list; continuing anyway")

    # 1) plain chat
    r1 = client.chat(
        [
            {"role": "system", "content": "Reply with exactly: PONG"},
            {"role": "user", "content": "ping"},
        ],
        max_tokens=64,
        temperature=0,
    )
    print("CHAT_OK", json.dumps({"text": r1.text[:200], "usage": r1.usage, "error": r1.error}, ensure_ascii=False))
    if r1.error:
        print("MINIMAX_SMOKE_FAIL chat", r1.error)
        return 1

    # 2) tool calling
    r2 = client.chat(
        [
            {
                "role": "system",
                "content": "You must call the search tool with query 'BrowseComp BM25'.",
            },
            {"role": "user", "content": "Find documents about BrowseComp."},
        ],
        tools=[SEARCH_TOOL_SCHEMA],
        tool_choice="auto",
        max_tokens=256,
        temperature=0,
    )
    print(
        "TOOLCALL_OK",
        json.dumps(
            {
                "text": (r2.text or "")[:200],
                "n_tool_calls": len(r2.tool_calls),
                "tool_calls": r2.tool_calls[:2],
                "finish_reason": r2.finish_reason,
                "usage": r2.usage,
                "error": r2.error,
            },
            ensure_ascii=False,
        ),
    )
    if r2.error:
        print("MINIMAX_SMOKE_FAIL tool", r2.error)
        return 1
    if not r2.tool_calls:
        print("MINIMAX_SMOKE_WARN no tool_calls; model may prefer JSON-only mode")

    # 3) multi-turn with fake tool result
    if r2.tool_calls:
        msgs = [
            {
                "role": "system",
                "content": "Use search tool then summarize.",
            },
            {"role": "user", "content": "Search for BrowseComp."},
            {
                "role": "assistant",
                "content": r2.text or "",
                "tool_calls": r2.tool_calls,
            },
            {
                "role": "tool",
                "tool_call_id": r2.tool_calls[0].get("id") or "call_0",
                "content": json.dumps(
                    {
                        "hits": [
                            {
                                "docid": "demo",
                                "snippet": "BrowseComp is a benchmark.",
                            }
                        ]
                    }
                ),
            },
        ]
        r3 = client.chat(msgs, tools=[SEARCH_TOOL_SCHEMA], max_tokens=256, temperature=0)
        print(
            "MULTITURN_OK",
            json.dumps(
                {"text": (r3.text or "")[:300], "usage": r3.usage, "error": r3.error},
                ensure_ascii=False,
            ),
        )
        if r3.error:
            print("MINIMAX_SMOKE_FAIL multiturn", r3.error)
            return 1

    print("MINIMAX_SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
