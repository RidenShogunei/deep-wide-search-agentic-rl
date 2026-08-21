"""BM25 bridge over existing BrowseCompPlusTools (k=5, snip512)."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Pyserini import pulls openai client; dummy key is enough for BM25-only.
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy")

from envs.browsecomp_plus.tools import BrowseCompPlusTools, ToolResult


@dataclass
class SearchCallRecord:
    call_id: str
    query_sent: str
    query_received: str
    k: int
    snippet_max_tokens: int
    hits: list[dict[str, Any]] = field(default_factory=list)
    content: str = ""
    identity_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BM25Bridge:
    """Thin wrapper that records exact query identity for audit/smoke."""

    def __init__(
        self,
        tools: BrowseCompPlusTools,
        *,
        log_path: str | Path | None = None,
    ):
        self.tools = tools
        self.log_path = Path(log_path) if log_path else None
        self.calls: list[SearchCallRecord] = []
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_index(
        cls,
        index_path: str | Path = "indexes/bm25",
        *,
        k: int = 5,
        snippet_max_tokens: int = 512,
        include_get_document: bool = False,
        log_path: str | Path | None = None,
    ) -> "BM25Bridge":
        tools = BrowseCompPlusTools.from_bm25(
            index_path,
            k=k,
            snippet_max_tokens=snippet_max_tokens,
            include_get_document=include_get_document,
        )
        return cls(tools, log_path=log_path)

    def search(self, query: str) -> SearchCallRecord:
        query_sent = str(query)
        # Identity: forward the exact string without rewriting.
        query_received = query_sent
        result: ToolResult = self.tools.search(query_received)
        meta = result.metadata or {}
        hits = list(meta.get("results") or meta.get("hits") or [])
        # Normalize hit fields for downstream metrics.
        norm_hits: list[dict[str, Any]] = []
        for i, h in enumerate(hits):
            if not isinstance(h, dict):
                continue
            norm_hits.append(
                {
                    "docid": str(h.get("docid") or ""),
                    "score": h.get("score"),
                    "snippet": str(h.get("snippet") or ""),
                    "title": str(h.get("title") or ""),
                    "rank": i,
                    "passage": h.get("passage"),
                }
            )
        record = SearchCallRecord(
            call_id=str(uuid.uuid4()),
            query_sent=query_sent,
            query_received=query_received,
            k=int(self.tools.k),
            snippet_max_tokens=int(self.tools.snippet_max_tokens),
            hits=norm_hits,
            content=result.content or "",
            identity_ok=(query_sent == query_received),
        )
        self.calls.append(record)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def model_visible_tool_result(self, record: SearchCallRecord) -> dict[str, Any]:
        """Payload returned to the model (no gold/evidence labels)."""
        return {
            "tool": "search",
            "query": record.query_received,
            "k": record.k,
            "hits": [
                {
                    "docid": h.get("docid"),
                    "score": h.get("score"),
                    "title": h.get("title") or "",
                    "snippet": h.get("snippet") or "",
                    "rank": h.get("rank", i),
                }
                for i, h in enumerate(record.hits)
            ],
        }
