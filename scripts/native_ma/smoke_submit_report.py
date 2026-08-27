#!/usr/bin/env python3
"""Smoke: BM25 sidecar submit_report accept / reject (no LLM required)."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from native_ma.bm25_http_server import BM25HttpServer


def _post(url: str, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{url}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return e.code, payload


def main() -> int:
    print("SMOKE_SUBMIT_REPORT_START", flush=True)
    index = ROOT / "indexes/bm25"
    if not index.is_dir():
        print(f"FAIL missing index: {index}", flush=True)
        return 1

    server = BM25HttpServer(index_path=index, k=5, snippet_max_tokens=512)
    url = server.start()
    print("SIDECAR", url, flush=True)
    try:
        st, bud = _post(url, "/budget", {"session_id": "smoke-submit", "max_calls": 3})
        assert st == 200, bud
        print("BUDGET", bud, flush=True)

        # Reject before any search
        st, rej0 = _post(
            url,
            "/submit_report",
            {
                "report": {
                    "subgoal": "smoke",
                    "status": "SUPPORTED",
                    "answer_or_finding": "Cristina Ortiz",
                    "claims": ["x"],
                    "evidence": [{"doc_id": "d", "quote_or_snippet": "Cristina Ortiz"}],
                }
            },
        )
        assert st == 400 and rej0.get("error") == "no_search_evidence", rej0
        print("REJECT_NO_SEARCH ok", flush=True)

        st, search = _post(
            url,
            "/search",
            {"query": "graphic designer Malaria Consortium Ogilvy WHO"},
        )
        assert st == 200, search
        hits = search.get("hits") or search.get("results") or []
        print("SEARCH n_hits=", len(hits), flush=True)
        # Prefer model_visible shape
        if not hits and isinstance(search.get("top_hits"), list):
            hits = search["top_hits"]
        snippet = ""
        docid = "unknown"
        for h in hits:
            snippet = str(h.get("snippet") or "")
            docid = str(h.get("docid") or h.get("doc_id") or docid)
            if snippet.strip():
                break
        if not snippet.strip():
            # Fall back: any text field in payload
            blob = json.dumps(search)
            print("WARN empty snippet; payload keys=", list(search.keys()), flush=True)
            print("FAIL no snippet to ground quote", flush=True)
            return 2

        # Invented quote → reject
        st, rej1 = _post(
            url,
            "/submit_report",
            {
                "report": {
                    "subgoal": "smoke",
                    "status": "SUPPORTED",
                    "answer_or_finding": "Fake Person",
                    "claims": ["Fake Person designed something"],
                    "evidence": [
                        {
                            "doc_id": docid,
                            "quote_or_snippet": "this quote is not in any snippet",
                        }
                    ],
                }
            },
        )
        assert st == 400 and rej1.get("error") == "report_rejected", rej1
        print("REJECT_BAD_QUOTE ok", rej1.get("errors"), flush=True)
        last_rej = server.get_last_reject()
        assert last_rej and last_rej.get("errors"), last_rej
        print("LAST_REJECT ok", flush=True)

        # Pull a short grounded span from the snippet
        finding = "Cristina Ortiz" if "Cristina Ortiz" in snippet else snippet.split()[0]
        # Take a verbatim quote chunk from the snippet
        quote = snippet[max(0, snippet.find(finding) - 20) : snippet.find(finding) + len(finding) + 40]
        quote = quote.strip() or snippet[:80]
        if finding not in snippet and finding not in quote:
            # Use first 12 chars of snippet as finding
            finding = snippet.strip()[:24].split()[0]
            quote = snippet[:120]

        st, ok = _post(
            url,
            "/submit_report",
            {
                "report": {
                    "subgoal": "smoke",
                    "status": "SUPPORTED",
                    "answer_or_finding": finding,
                    "claims": [f"{finding} appears in corpus"],
                    "evidence": [
                        {
                            "doc_id": docid,
                            "quote_or_snippet": quote,
                            "source_rank": 0,
                        }
                    ],
                    "sources": [docid],
                }
            },
        )
        assert st == 200 and ok.get("ok") is True, ok
        accepted = server.get_accepted_report()
        assert accepted is not None
        assert server.get_last_reject() is None
        assert accepted.get("answer_or_finding") == finding
        print(
            "ACCEPT ok",
            json.dumps(
                {
                    "finding": finding,
                    "n_evidence": len(accepted.get("evidence") or []),
                    "status": accepted.get("status"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        print("SMOKE_SUBMIT_REPORT_PASS", flush=True)
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
