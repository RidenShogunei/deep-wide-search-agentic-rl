"""Long-lived BM25 HTTP sidecar for Harness ``search`` / ``submit_report`` tools."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from native_ma.bm25_bridge import BM25Bridge
from native_ma.protocol import (
    looks_like_uncertainty_prose,
    quote_supported_by_snippets,
    report_has_substantive_conclusion,
)
from native_ma.protocol import SubReportNative, EvidenceItem


class BM25HttpServer:
    """Process-local HTTP server wrapping one ``BM25Bridge`` instance.

    Hard search budget + snippet cache + grounded ``submit_report`` validation
    are enforced per active Sub session (one Sub at a time assumed).
    """

    def __init__(
        self,
        *,
        index_path: str | Path = "indexes/bm25",
        k: int = 5,
        snippet_max_tokens: int = 512,
        log_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        bridge: BM25Bridge | None = None,
    ):
        self.bridge = bridge or BM25Bridge.from_index(
            index_path,
            k=k,
            snippet_max_tokens=snippet_max_tokens,
            log_path=log_path,
        )
        self._host = host
        self._port = int(port)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""
        self._lock = threading.Lock()
        self._budget_session_id: str | None = None
        self._budget_max: int | None = None
        self._budget_used: int = 0
        self._snippet_corpus: str = ""
        self._hit_docids: list[str] = []
        self._accepted_report: dict[str, Any] | None = None
        self._last_reject: dict[str, Any] | None = None

    def set_budget(self, *, session_id: str, max_calls: int) -> dict[str, Any]:
        """Reset the active Sub search budget and clear snippet/report state."""
        with self._lock:
            self._budget_session_id = str(session_id)
            self._budget_max = max(0, int(max_calls))
            self._budget_used = 0
            self._snippet_corpus = ""
            self._hit_docids = []
            self._accepted_report = None
            self._last_reject = None
            return {
                "session_id": self._budget_session_id,
                "max_calls": self._budget_max,
                "used": self._budget_used,
            }

    def budget_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self._budget_session_id,
                "max_calls": self._budget_max,
                "used": self._budget_used,
                "remaining": (
                    None
                    if self._budget_max is None
                    else max(0, self._budget_max - self._budget_used)
                ),
                "n_snippet_chars": len(self._snippet_corpus),
                "n_hit_docids": len(self._hit_docids),
                "has_accepted_report": self._accepted_report is not None,
            }

    def get_accepted_report(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._accepted_report) if self._accepted_report else None

    def get_last_reject(self) -> dict[str, Any] | None:
        """Last submit_report rejection payload (for runner retry prompts)."""
        with self._lock:
            return dict(self._last_reject) if self._last_reject else None

    def _search_with_budget(self, query: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self._budget_max is not None and self._budget_used >= self._budget_max:
                return 429, {
                    "error": "budget_exhausted",
                    "session_id": self._budget_session_id,
                    "max_calls": self._budget_max,
                    "used": self._budget_used,
                    "message": (
                        f"search budget exhausted ({self._budget_used}/"
                        f"{self._budget_max}). Call submit_report now."
                    ),
                }
            if self._budget_max is not None:
                self._budget_used += 1
                used = self._budget_used
                max_calls = self._budget_max
            else:
                used = None
                max_calls = None

        record = self.bridge.search(query)
        payload = self.bridge.model_visible_tool_result(record)

        with self._lock:
            parts = [self._snippet_corpus] if self._snippet_corpus else []
            for h in record.hits:
                sn = str(h.get("snippet") or "")
                if sn:
                    parts.append(sn)
                docid = str(h.get("docid") or "").strip()
                if docid:
                    self._hit_docids.append(docid)
            self._snippet_corpus = "\n".join(parts)
            if max_calls is not None:
                payload["budget"] = {
                    "session_id": self._budget_session_id,
                    "used": used,
                    "max_calls": max_calls,
                    "remaining": max(0, max_calls - int(used or 0)),
                }
        return 200, payload

    def _validate_and_accept_report(
        self, report_obj: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            session_id = self._budget_session_id
            corpus = self._snippet_corpus
            hit_docids = list(self._hit_docids)

        if not session_id:
            return 400, {
                "error": "no_active_session",
                "message": "Call /budget before submit_report.",
            }
        if not corpus.strip():
            return 400, {
                "error": "no_search_evidence",
                "message": "You must call search at least once before submit_report.",
            }

        # Normalize evidence list
        raw_ev = report_obj.get("evidence") or []
        if isinstance(raw_ev, str):
            try:
                raw_ev = json.loads(raw_ev)
            except json.JSONDecodeError:
                raw_ev = []
        evidence_items: list[EvidenceItem] = []
        if isinstance(raw_ev, list):
            for i, e in enumerate(raw_ev):
                if not isinstance(e, dict):
                    continue
                evidence_items.append(
                    EvidenceItem(
                        doc_id=str(e.get("doc_id") or e.get("docid") or ""),
                        title=str(e.get("title") or ""),
                        quote_or_snippet=str(e.get("quote_or_snippet") or e.get("quote") or ""),
                        source_rank=int(e.get("source_rank") or i),
                    )
                )

        claims = report_obj.get("claims") or []
        if isinstance(claims, str):
            try:
                claims = json.loads(claims)
            except json.JSONDecodeError:
                claims = [claims] if claims.strip() else []
        if not isinstance(claims, list):
            claims = []

        sources = report_obj.get("sources") or []
        if isinstance(sources, str):
            try:
                sources = json.loads(sources)
            except json.JSONDecodeError:
                sources = [sources] if sources.strip() else []
        if not isinstance(sources, list):
            sources = []

        report = SubReportNative(
            subgoal=str(report_obj.get("subgoal") or ""),
            status=str(report_obj.get("status") or "PARTIAL").upper(),
            answer_or_finding=str(report_obj.get("answer_or_finding") or "").strip(),
            evidence=evidence_items,
            remaining_uncertainty=str(report_obj.get("remaining_uncertainty") or ""),
            suggested_next_hop=str(report_obj.get("suggested_next_hop") or ""),
            claims=[str(c).strip() for c in claims if str(c).strip()],
            sources=[str(s).strip() for s in sources if str(s).strip()],
        )

        errors: list[str] = []
        finding = report.answer_or_finding
        if not finding or looks_like_uncertainty_prose(finding):
            errors.append(
                "answer_or_finding must be a short concrete span (not empty/uncertain prose)"
            )
        if not report.claims:
            errors.append("claims must include at least one short fact")
        grounded_quotes = [
            e
            for e in report.evidence
            if quote_supported_by_snippets(e.quote_or_snippet or "", corpus)
        ]
        if not grounded_quotes:
            errors.append(
                "evidence must include at least one quote_or_snippet copied verbatim "
                "from a search hit snippet"
            )
        # Finding should appear in snippets or in a grounded quote.
        if finding and not looks_like_uncertainty_prose(finding):
            finding_in_corpus = quote_supported_by_snippets(
                finding, corpus, min_len=min(3, len(finding))
            )
            finding_in_quote = any(
                quote_supported_by_snippets(
                    finding, e.quote_or_snippet or "", min_len=min(3, len(finding))
                )
                for e in grounded_quotes
            )
            if not (finding_in_corpus or finding_in_quote):
                errors.append(
                    "answer_or_finding must appear verbatim in a search snippet "
                    "or in a grounded evidence quote"
                )
        if not report_has_substantive_conclusion(report):
            errors.append("report lacks a substantive conclusion")

        if errors:
            reject_payload = {
                "error": "report_rejected",
                "message": "submit_report rejected. Fix and call submit_report again.",
                "errors": errors,
                "hint": (
                    "Copy short quotes from tool search snippets; keep answer_or_finding "
                    "as the shortest span that answers the subgoal and appears in those snippets."
                ),
                "n_snippet_chars": len(corpus),
                "sample_docids": hit_docids[:8],
            }
            with self._lock:
                self._last_reject = dict(reject_payload)
            return 400, reject_payload

        # Keep only grounded evidence for the accepted payload.
        report.evidence = grounded_quotes
        if not report.sources:
            report.sources = [e.doc_id for e in grounded_quotes if e.doc_id]
        accepted = report.to_dict()
        with self._lock:
            self._accepted_report = accepted
            self._last_reject = None
        return 200, {
            "ok": True,
            "message": "report accepted",
            "report": accepted,
            "session_id": session_id,
        }

    def start(self) -> str:
        if self._httpd is not None:
            return self.base_url

        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
                return

            def _json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    return {}
                return payload if isinstance(payload, dict) else {}

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    self._json(200, {"ok": True, **server.budget_status()})
                    return
                if parsed.path == "/budget":
                    self._json(200, server.budget_status())
                    return
                if parsed.path == "/report":
                    rep = server.get_accepted_report()
                    if rep is None:
                        self._json(404, {"error": "no_accepted_report"})
                        return
                    self._json(200, {"ok": True, "report": rep})
                    return
                if parsed.path != "/search":
                    self._json(404, {"error": "not_found"})
                    return
                qs = parse_qs(parsed.query)
                query = (qs.get("q") or qs.get("query") or [""])[0]
                if not str(query).strip():
                    self._json(400, {"error": "missing_query"})
                    return
                code, payload = server._search_with_budget(str(query))
                self._json(code, payload)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                payload = self._read_json()
                if parsed.path == "/budget":
                    session_id = str(payload.get("session_id") or "").strip()
                    max_calls = int(payload.get("max_calls") or 0)
                    if not session_id:
                        self._json(400, {"error": "missing_session_id"})
                        return
                    self._json(
                        200, server.set_budget(session_id=session_id, max_calls=max_calls)
                    )
                    return
                if parsed.path in {"/report", "/submit_report"}:
                    report_obj = payload.get("report")
                    if isinstance(report_obj, str):
                        try:
                            report_obj = json.loads(report_obj)
                        except json.JSONDecodeError:
                            self._json(400, {"error": "invalid_report_json"})
                            return
                    if not isinstance(report_obj, dict):
                        # Allow flat body as the report itself.
                        report_obj = {
                            k: v
                            for k, v in payload.items()
                            if k not in {"session_id"}
                        }
                    code, out = server._validate_and_accept_report(report_obj)
                    self._json(code, out)
                    return
                if parsed.path != "/search":
                    self._json(404, {"error": "not_found"})
                    return
                query = str(payload.get("query") or "").strip()
                if not query:
                    self._json(400, {"error": "missing_query"})
                    return
                code, out = server._search_with_budget(query)
                self._json(code, out)

        httpd = ThreadingHTTPServer((self._host, self._port), Handler)
        self._httpd = httpd
        self._port = int(httpd.server_address[1])
        self.base_url = f"http://{self._host}:{self._port}"
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="BM25 HTTP sidecar for Harness search tool")
    ap.add_argument("--index", default=os.environ.get("BCPLUS_INDEX", "indexes/bm25"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--snippet-max-tokens", type=int, default=512)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--log", default=os.environ.get("BCPLUS_SEARCH_LOG", ""))
    args = ap.parse_args()
    server = BM25HttpServer(
        index_path=args.index,
        k=args.k,
        snippet_max_tokens=args.snippet_max_tokens,
        log_path=args.log or None,
        host=args.host,
        port=args.port,
    )
    url = server.start()
    print(json.dumps({"base_url": url, "pid": os.getpid()}, ensure_ascii=False), flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
