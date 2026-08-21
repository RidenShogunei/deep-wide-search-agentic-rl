#!/usr/bin/env python3
"""CLI wrapper for BM25 bridge (Harness bash path + query-identity smoke)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("OPENAI_API_KEY", "sk-dummy")

from native_ma.bm25_bridge import BM25Bridge


def main() -> int:
    p = argparse.ArgumentParser(description="BrowseComp-Plus BM25 search CLI")
    p.add_argument("command", choices=["search"], help="Tool command")
    p.add_argument("--query", required=True, help="Exact search query string")
    p.add_argument("--index", default=os.environ.get("BCPLUS_INDEX", "indexes/bm25"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--snippet-max-tokens", type=int, default=512)
    p.add_argument(
        "--log",
        default=os.environ.get("BCPLUS_SEARCH_LOG", ""),
        help="Append JSONL call log for identity audit",
    )
    args = p.parse_args()

    bridge = BM25Bridge.from_index(
        args.index,
        k=args.k,
        snippet_max_tokens=args.snippet_max_tokens,
        log_path=args.log or None,
    )
    if args.command == "search":
        record = bridge.search(args.query)
        out = {
            "query_sent": record.query_sent,
            "query_received": record.query_received,
            "identity_ok": record.identity_ok,
            "call_id": record.call_id,
            "hits": record.hits,
            "content": record.content,
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0 if record.identity_ok else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
