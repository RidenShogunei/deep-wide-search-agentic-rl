"""Episode SearchState: unknowns, hypotheses, and query helpers for multi-hop search."""

from __future__ import annotations

import re
from typing import Any


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def constraints_from_question(question: str, max_n: int = 6) -> list[str]:
    """Cheap constraint list for Main/Sub SearchState (no LLM)."""
    q = question or ""
    out: list[str] = []
    for m in re.findall(r'"([^"]{4,80})"', q):
        out.append(m.strip())
    years = re.findall(r"\b(?:19|20)\d{2}\b", q)
    if years:
        out.append("years: " + ", ".join(dict.fromkeys(years)))
    # short clause-like fragments separated by ';'/'.'
    for part in re.split(r"[.;]", q):
        part = part.strip()
        if 40 <= len(part) <= 140:
            out.append(part[:120])
        if len(out) >= max_n:
            break
    # dedupe
    seen: set[str] = set()
    uniq: list[str] = []
    for x in out:
        k = _norm(x)
        if not k or k in seen:
            continue
        seen.add(k)
        uniq.append(x)
        if len(uniq) >= max_n:
            break
    if not uniq:
        uniq = ["all factual constraints stated in the question"]
    return uniq


def empty_search_state(question: str = "") -> dict[str, Any]:
    return {
        "phase": "explore",  # explore | entity | verify
        "unknown_constraints": constraints_from_question(question),
        "hypotheses": [],
        "resolved_hints": [],
    }


def novel_token_fraction(query: str, question: str) -> float:
    qt = set(re.findall(r"[a-z0-9]{4,}", _norm(query)))
    qn = set(re.findall(r"[a-z0-9]{4,}", _norm(question)))
    if not qt:
        return 0.0
    return len(qt - qn) / len(qt)


def is_entity_query(query: str, question: str) -> bool:
    """Heuristic: query introduces enough tokens / proper names absent from question."""
    if novel_token_fraction(query, question) >= 0.35:
        return True
    proper = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b", query or "")
    qn = _norm(question)
    for p in proper:
        if len(p) >= 4 and _norm(p) not in qn:
            return True
    return False


_GOALISH_PREFIX = re.compile(
    r"^(gather evidence to help answer:\s*|multi-hop search:\s*|"
    r"find\s+|identify\s+|investigate\s+|resolve\s+)",
    re.I,
)


def looks_like_verbatim_goal(query: str, goal: str) -> bool:
    q = _norm(query)
    g = _norm(goal)
    if not q:
        return False
    if _GOALISH_PREFIX.search(query or ""):
        return True
    if g and q[:60] and q[:60] in g:
        return True
    if g and g[:60] and g[:60] in q and len(q) >= 40:
        return True
    # high overlap of long query with goal
    qt = set(re.findall(r"[a-z0-9]{4,}", q))
    gt = set(re.findall(r"[a-z0-9]{4,}", g))
    if len(qt) >= 8 and gt and len(qt & gt) / len(qt) >= 0.85:
        return True
    return False


def query_contains_hypothesis(query: str, hypotheses: list[str]) -> bool:
    q = _norm(query)
    for h in hypotheses or []:
        hh = _norm(h)
        if len(hh) >= 3 and hh in q:
            return True
        # token overlap for multi-word names
        toks = [t for t in re.findall(r"[a-z0-9]{3,}", hh) if len(t) >= 4]
        if toks and all(t in q for t in toks):
            return True
    return False


def enforce_query_policy(
    query: str,
    *,
    goal: str,
    question: str,
    search_state: dict[str, Any] | None,
    prepend_hypothesis: bool = True,
) -> tuple[str, str | None]:
    """Return (possibly rewritten query, note). Soft rewrite for runtime guard."""
    ss = search_state or {}
    hyps = list(ss.get("hypotheses") or [])
    note = None
    q = (query or "").strip()
    if not q:
        return q, "empty_query"

    if looks_like_verbatim_goal(q, goal):
        # strip instructional prefix then keep distinctive content words
        stripped = _GOALISH_PREFIX.sub("", q).strip()
        src = stripped or goal or question
        stop = {
            "gather",
            "evidence",
            "help",
            "answer",
            "question",
            "find",
            "identify",
            "investigate",
            "multi",
            "hop",
            "search",
            "first",
            "retrieve",
            "with",
            "sharp",
            "constraints",
            "extract",
            "candidate",
            "entities",
            "from",
            "snippets",
            "then",
            "those",
            "focus",
            "verify",
            "expand",
        }
        toks = [
            t
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{3,}", src)
            if t.lower() not in stop
        ]
        q = " ".join(toks[:8])[:180] or stripped[:180]
        note = "compressed_verbatim_goal"

    words = q.split()
    if len(words) > 10:
        q = " ".join(words[:8])[:180]
        note = (note + "+" if note else "") + "trim_long_query"

    if (
        prepend_hypothesis
        and hyps
        and not query_contains_hypothesis(q, hyps)
    ):
        q = f"{hyps[0]} {q}".strip()[:200]
        note = (note + "+" if note else "") + "prepend_hypothesis"

    return q, note


def hypotheses_from_report(report: dict[str, Any] | None, limit: int = 5) -> list[str]:
    """Pull candidate entity strings from a Sub report."""
    if not report:
        return []
    # Use model-authored claims only; raw snippet/evidence text pollutes hops
    # (e.g. page titles like "England Test Cricketers" from BM25 metadata).
    claims = report.get("claims") or []
    if isinstance(claims, str):
        claims = [claims]
    blob = " ".join(str(x) for x in claims)
    if not blob.strip():
        return []
    # Prefer "Candidate entity..." patterns and Proper Case spans
    out: list[str] = []
    for m in re.finditer(
        r"(?i)candidate entity[^:]*:\s*([A-Z][\w\s\-\.]{2,60})", blob
    ):
        out.append(m.group(1).strip())
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b", blob):
        out.append(m.group(1).strip())
    # dedupe
    seen: set[str] = set()
    uniq: list[str] = []
    for x in out:
        k = _norm(x)
        if len(k) < 3 or k in seen:
            continue
        if k in {"the", "this", "that", "candidate entity"}:
            continue
        seen.add(k)
        uniq.append(x)
        if len(uniq) >= limit:
            break
    return uniq


def merge_search_state(
    state: dict[str, Any],
    *,
    report: dict[str, Any] | None = None,
    queries: list[str] | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Update episode state after a Sub finishes."""
    st = dict(state or empty_search_state(question))
    st.setdefault("hypotheses", [])
    st.setdefault("unknown_constraints", [])
    st.setdefault("resolved_hints", [])
    for h in hypotheses_from_report(report):
        if _norm(h) not in {_norm(x) for x in st["hypotheses"]}:
            st["hypotheses"].append(h)
    st["hypotheses"] = st["hypotheses"][:5]
    for q in queries or []:
        if is_entity_query(q, question) or query_contains_hypothesis(
            q, st["hypotheses"]
        ):
            st["phase"] = "entity"
    if st["hypotheses"] and st.get("phase") == "explore":
        st["phase"] = "entity"
    return st
