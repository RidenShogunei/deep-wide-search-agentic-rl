#!/usr/bin/env python3
"""Stage A: BM25 bridge query-identity smoke."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.env_bootstrap import bootstrap_env

bootstrap_env(ROOT)

from native_ma.bm25_bridge import BM25Bridge


def main() -> int:
    q = "BrowseComp Plus BM25 identity probe 42"
    log = ROOT / "outputs/native_ma/bm25_identity.jsonl"
    if log.exists():
        log.unlink()
    bridge = BM25Bridge.from_index(
        ROOT / "indexes/bm25", k=5, snippet_max_tokens=512, log_path=log
    )
    rec = bridge.search(q)
    print(
        "BRIDGE_OK",
        json.dumps(
            {
                "query_sent": rec.query_sent,
                "query_received": rec.query_received,
                "identity_ok": rec.identity_ok,
                "n_hits": len(rec.hits),
                "top_docid": (rec.hits[0].get("docid") if rec.hits else None),
            },
            ensure_ascii=False,
        ),
    )
    if not rec.identity_ok or rec.query_sent != q:
        print("BM25_SMOKE_FAIL identity")
        return 1

    # CLI path must preserve the same query string.
    cli = subprocess.run(
        [
            sys.executable,
            str(ROOT / "native_ma/bm25_cli.py"),
            "search",
            "--query",
            q,
            "--index",
            str(ROOT / "indexes/bm25"),
            "--log",
            str(ROOT / "outputs/native_ma/bm25_cli_identity.jsonl"),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env={**os.environ, "OPENAI_API_KEY": "sk-dummy"},
    )
    if cli.returncode != 0:
        print("BM25_SMOKE_FAIL cli", cli.stderr[:500])
        return 1
    cli_obj = json.loads(cli.stdout.strip().splitlines()[-1])
    print(
        "CLI_OK",
        json.dumps(
            {
                "query_sent": cli_obj.get("query_sent"),
                "query_received": cli_obj.get("query_received"),
                "identity_ok": cli_obj.get("identity_ok"),
                "n_hits": len(cli_obj.get("hits") or []),
            },
            ensure_ascii=False,
        ),
    )
    if cli_obj.get("query_received") != q:
        print("BM25_SMOKE_FAIL cli identity")
        return 1

    print("BM25_SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
