"""Tool wrappers around BrowseComp-Plus searcher (search / get_document).

Official main-eval defaults (BrowseComp-Plus README / clients):
  - k=5
  - search snippet_max_tokens=512 via Qwen/Qwen3-0.6B tokenizer
  - get_document off unless explicitly enabled (--get_document / include_get_document)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Same tokenizer official MCP / openai_client use for snippet truncation.
_SNIPPET_TOKENIZER_NAME = "Qwen/Qwen3-0.6B"
_snippet_tokenizer = None


OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Perform a search on the BrowseComp-Plus knowledge corpus. "
                "Returns top-k hits with docid, score, and snippet "
                "(snippet truncated to snippet_max_tokens)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "Retrieve a full document by its docid from the corpus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "docid": {"type": "string", "description": "Document ID to retrieve"}
                },
                "required": ["docid"],
            },
        },
    },
]


@dataclass
class ToolResult:
    name: str
    args: dict[str, Any]
    content: str
    metadata: dict[str, Any]


def _get_snippet_tokenizer():
    """Lazy-load official BrowseComp-Plus snippet tokenizer (Qwen/Qwen3-0.6B)."""
    global _snippet_tokenizer
    if _snippet_tokenizer is not None:
        return _snippet_tokenizer
    from transformers import AutoTokenizer

    try:
        _snippet_tokenizer = AutoTokenizer.from_pretrained(
            _SNIPPET_TOKENIZER_NAME,
            trust_remote_code=True,
            local_files_only=True,
        )
    except OSError:
        _snippet_tokenizer = AutoTokenizer.from_pretrained(
            _SNIPPET_TOKENIZER_NAME, trust_remote_code=True
        )
    return _snippet_tokenizer


def truncate_snippet(text: str, max_tokens: int = 512) -> str:
    """Truncate like third_party/BrowseComp-Plus/searcher/tools.py."""
    if max_tokens <= 0 or not text:
        return text
    # Avoid encoding multi-100k-token corpus docs just to keep the head.
    # ~8 chars/token is a safe upper bound for Latin/CJK mixtures.
    max_chars = max(1024, int(max_tokens) * 8)
    if len(text) > max_chars:
        text = text[:max_chars]
    tokenizer = _get_snippet_tokenizer()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)


def truncate_query_window(text: str, query: str, max_tokens: int = 2048) -> str:
    """Keep a token window centered on the densest query-term hit.

    Used for live interface ablation when the answer is not near doc start.
    """
    if max_tokens <= 0 or not text:
        return text
    tokenizer = _get_snippet_tokenizer()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    q_terms = sorted(
        {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query or "")},
        key=len,
        reverse=True,
    )
    if not q_terms:
        return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)

    # Character-centered crop first (avoids bad char→token linear maps), then
    # re-encode and head-truncate to max_tokens.
    low = text.lower()
    char_hits = [low.find(t) for t in q_terms if t in low]
    char_hits = [i for i in char_hits if i >= 0]
    if char_hits:
        hit = min(char_hits)
        # ~4 chars/token heuristic with generous pad, then exact token truncate.
        pad = max_tokens * 6
        left = max(0, hit - pad // 2)
        right = min(len(text), hit + pad // 2)
        crop = text[left:right]
        return truncate_snippet(crop, max_tokens)

    # Fallback: score coarse sliding windows on tokens.
    stride = max(64, max_tokens // 4)
    best_i = 0
    best_score = -1
    last_start = max(0, len(tokens) - max_tokens)
    for start in range(0, last_start + 1, stride):
        blob = tokenizer.decode(
            tokens[start : start + max_tokens], skip_special_tokens=True
        ).lower()
        score = sum(1 for t in q_terms if t in blob)
        if score > best_score:
            best_score = score
            best_i = start
    if last_start > 0 and (last_start % stride) != 0:
        blob = tokenizer.decode(
            tokens[last_start : last_start + max_tokens], skip_special_tokens=True
        ).lower()
        score = sum(1 for t in q_terms if t in blob)
        if score > best_score:
            best_i = last_start
    return tokenizer.decode(
        tokens[best_i : best_i + max_tokens], skip_special_tokens=True
    )


class BrowseCompPlusTools:
    """Thin wrapper over official BrowseComp-Plus BaseSearcher implementations."""

    def __init__(
        self,
        searcher,
        k: int = 5,
        snippet_max_tokens: int = 512,
        include_get_document: bool = False,
        snippet_max_chars: int | None = None,
        auto_append_documents: int = 0,
        doc_max_tokens: int = 2048,
        passage_window: str = "head",
    ):
        del snippet_max_chars  # legacy unused; official uses token truncation
        self.searcher = searcher
        self.k = k
        self.snippet_max_tokens = int(snippet_max_tokens)
        self.include_get_document = bool(include_get_document)
        # After each search, append truncated full-doc passages for top-N hits
        # (deterministic interface ablation; frozen Sub need not call get_document).
        self.auto_append_documents = max(0, int(auto_append_documents))
        self.doc_max_tokens = int(doc_max_tokens)
        self.passage_window = str(passage_window or "head").lower()

    def _passage(self, text: str, query: str = "", max_tokens: int | None = None) -> str:
        ntok = int(self.doc_max_tokens if max_tokens is None else max_tokens)
        if self.passage_window == "query":
            return truncate_query_window(text, query, ntok)
        return truncate_snippet(text, ntok)

    @classmethod
    def from_bm25(
        cls,
        index_path: str | Path,
        browsecomp_plus_root: str | Path | None = None,
        k: int = 5,
        snippet_max_tokens: int = 512,
        include_get_document: bool = False,
        snippet_max_chars: int | None = None,
        auto_append_documents: int = 0,
        doc_max_tokens: int = 2048,
        passage_window: str = "head",
    ) -> "BrowseCompPlusTools":
        """Load official BrowseComp-Plus Lucene BM25 index via Pyserini."""
        del browsecomp_plus_root
        from pyserini.search.lucene import LuceneSearcher

        index_path = str(Path(index_path).resolve())
        lucene = LuceneSearcher(index_path)

        class _OfficialBM25Searcher:
            def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
                hits = lucene.search(query, k)
                results = []
                for hit in hits:
                    raw = json.loads(hit.lucene_document.get("raw"))
                    results.append(
                        {"docid": hit.docid, "score": hit.score, "text": raw["contents"]}
                    )
                return results

            def get_document(self, docid: str) -> Optional[dict[str, Any]]:
                doc = lucene.doc(docid)
                if doc is None:
                    return None
                return {"docid": docid, "text": json.loads(doc.raw())["contents"]}

        return cls(
            searcher=_OfficialBM25Searcher(),
            k=k,
            snippet_max_tokens=snippet_max_tokens,
            include_get_document=include_get_document,
            snippet_max_chars=snippet_max_chars,
            auto_append_documents=auto_append_documents,
            doc_max_tokens=doc_max_tokens,
            passage_window=passage_window,
        )

    def tool_schemas(self) -> list[dict[str, Any]]:
        schemas = [OPENAI_TOOL_SCHEMAS[0]]
        if self.include_get_document:
            schemas.append(OPENAI_TOOL_SCHEMAS[1])
        return schemas

    def allowed_tool_names(self) -> set[str]:
        names = {"search"}
        if self.include_get_document:
            names.add("get_document")
        return names

    def search(self, query: str) -> ToolResult:
        hits = self.searcher.search(query, self.k) or []
        display = []
        slim = []
        for i, h in enumerate(hits, 1):
            text = h.get("text") or h.get("snippet") or ""
            snippet = truncate_snippet(str(text), self.snippet_max_tokens)
            item = {
                "docid": str(h.get("docid")),
                "score": h.get("score"),
                "snippet": snippet,
            }
            slim.append(item)
            display.append(
                f"{i}. docid={item['docid']} score={item['score']}\n{snippet}"
            )

        appended: list[dict[str, Any]] = []
        if self.auto_append_documents > 0 and hits:
            n_app = min(self.auto_append_documents, len(hits))
            for h in hits[:n_app]:
                docid = str(h.get("docid"))
                full = h.get("text") or h.get("snippet") or ""
                if not full and hasattr(self.searcher, "get_document"):
                    doc = self.searcher.get_document(docid)
                    full = (doc or {}).get("text") or ""
                passage = self._passage(str(full), query=query)
                appended.append({"docid": docid, "passage": passage})
                display.append(
                    f"[auto_document] docid={docid}\n{passage}"
                )
                # Expose passage for answer_in_snippets metrics.
                for row in slim:
                    if row.get("docid") == docid:
                        row["passage"] = passage
                        break

        content = (
            f"Search results for: {query}\n\n" + "\n\n".join(display)
            if display
            else f"No search results found for: {query}"
        )
        return ToolResult(
            name="search",
            args={"query": query},
            content=content,
            metadata={
                "query": query,
                "results": slim,
                "count": len(slim),
                "auto_appended": appended,
                "auto_append_documents": self.auto_append_documents,
                "doc_max_tokens": self.doc_max_tokens,
                "passage_window": self.passage_window,
            },
        )

    def get_document(self, docid: str, query: str = "") -> ToolResult:
        """Full document text (only when include_get_document=True)."""
        doc = self.searcher.get_document(docid)
        if not doc:
            content = f"Document not found: {docid}"
            meta: dict[str, Any] = {"docid": docid, "found": False}
        else:
            text = doc.get("text") or doc.get("snippet") or ""
            # Cap context for live Sub; full corpus docs can be very long.
            passage = self._passage(str(text), query=query)
            content = f"Document {docid}:\n\n{passage}"
            meta = {
                "docid": docid,
                "found": True,
                "length": len(str(text)),
                "passage": passage,
                "doc_max_tokens": self.doc_max_tokens,
                "passage_window": self.passage_window,
            }
        return ToolResult(
            name="get_document",
            args={"docid": docid},
            content=content,
            metadata=meta,
        )

    def call(self, name: str, args: dict[str, Any] | str) -> ToolResult:
        if isinstance(args, str):
            args = json.loads(args) if args else {}
        if name == "search":
            return self.search(str(args.get("query", "")))
        if name == "get_document":
            if not self.include_get_document:
                return ToolResult(
                    name="get_document",
                    args={"docid": str(args.get("docid", ""))},
                    content=(
                        "get_document is disabled (BrowseComp-Plus main-eval "
                        "uses search-only with 512-token snippets)."
                    ),
                    metadata={"disabled": True},
                )
            return self.get_document(
                str(args.get("docid", "")), query=str(args.get("query", ""))
            )
        raise ValueError(f"Unknown tool: {name}")
