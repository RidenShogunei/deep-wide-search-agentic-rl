"""Tool wrappers around BrowseComp-Plus searcher (search / get_document).

Official main-eval defaults (BrowseComp-Plus README / clients):
  - k=5
  - search snippet_max_tokens=512 via Qwen/Qwen3-0.6B tokenizer
  - get_document off unless explicitly enabled (--get_document / include_get_document)
"""

from __future__ import annotations

import json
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

    _snippet_tokenizer = AutoTokenizer.from_pretrained(
        _SNIPPET_TOKENIZER_NAME, trust_remote_code=True
    )
    return _snippet_tokenizer


def truncate_snippet(text: str, max_tokens: int = 512) -> str:
    """Truncate like third_party/BrowseComp-Plus/searcher/tools.py."""
    if max_tokens <= 0 or not text:
        return text
    tokenizer = _get_snippet_tokenizer()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)


class BrowseCompPlusTools:
    """Thin wrapper over official BrowseComp-Plus BaseSearcher implementations."""

    def __init__(
        self,
        searcher,
        k: int = 5,
        snippet_max_tokens: int = 512,
        include_get_document: bool = False,
        snippet_max_chars: int | None = None,
    ):
        del snippet_max_chars  # legacy unused; official uses token truncation
        self.searcher = searcher
        self.k = k
        self.snippet_max_tokens = int(snippet_max_tokens)
        self.include_get_document = bool(include_get_document)

    @classmethod
    def from_bm25(
        cls,
        index_path: str | Path,
        browsecomp_plus_root: str | Path | None = None,
        k: int = 5,
        snippet_max_tokens: int = 512,
        include_get_document: bool = False,
        snippet_max_chars: int | None = None,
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
        content = (
            f"Search results for: {query}\n\n" + "\n\n".join(display)
            if display
            else f"No search results found for: {query}"
        )
        return ToolResult(
            name="search",
            args={"query": query},
            content=content,
            metadata={"query": query, "results": slim, "count": len(slim)},
        )

    def get_document(self, docid: str) -> ToolResult:
        """Full document text (only when include_get_document=True)."""
        doc = self.searcher.get_document(docid)
        if not doc:
            content = f"Document not found: {docid}"
            meta: dict[str, Any] = {"docid": docid, "found": False}
        else:
            text = doc.get("text") or doc.get("snippet") or ""
            content = f"Document {docid}:\n\n{text}"
            meta = {"docid": docid, "found": True, "length": len(text)}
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
            return self.get_document(str(args.get("docid", "")))
        raise ValueError(f"Unknown tool: {name}")
