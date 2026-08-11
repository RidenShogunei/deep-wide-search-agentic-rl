"""Shared snippet → claim cleaning for Sub/Main SFT converters."""

from __future__ import annotations

import re


_FRONTMATTER_RE = re.compile(
    r"(?is)^(?:---\s*)?(?:title|author|date|name)\s*:\s*[^\n]*\n?"
)
_META_LINE_RE = re.compile(
    r"(?im)^(?:title|author|date|name|region|authority control[^:]*|international|national|worldcat)\s*:.*$"
)
_CHROME_RE = re.compile(
    r"(?i)\b(?:advanced search|search filter|authority control databases|"
    r"skip to (?:content|navigation)|edit links|table of contents|"
    r"find(?:ing)? aid|click here|home\s*>|main menu)\b"
)
_JUNK_CLAIM_RE = re.compile(
    r"(?i)^(copyright\b|©|\(c\)|all rights reserved|back\b|home\b|menu\b|"
    r"archives?\b|overview\b|contents\b|navigation\b)"
)


def strip_snippet_chrome(text: str) -> str:
    """Remove BM25 / wiki / catalog chrome; keep prose body."""
    text = text or ""
    text = re.sub(r"<tool_call>[\s\S]*?</tool_call>", " ", text)
    text = re.sub(r"\[tool:[^\]]+\]", " ", text)
    for _ in range(8):
        new = _FRONTMATTER_RE.sub("", text, count=1).lstrip()
        if new == text:
            break
        text = new
    text = re.sub(r"(?m)^---\s*$", " ", text)
    text = _META_LINE_RE.sub(" ", text)
    text = _CHROME_RE.sub(" ", text)
    text = re.sub(r"[<>]{2,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -|\t>")
    return text


def is_bad_claim(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 20:
        return True
    low = t.lower()
    if any(k in low for k in ("date:", "author:", "title:", "advanced search", "---")):
        return True
    if _JUNK_CLAIM_RE.search(t):
        return True
    if "copyright" in low or "©" in t:
        return True
    if "table of contents" in low or "finding aid" in low:
        return True
    # Mostly navigation / breadcrumbs
    if t.count(">") >= 2 or t.count("<") >= 2:
        return True
    # Too few letters vs symbols
    letters = sum(ch.isalpha() for ch in t)
    if letters < 15:
        return True
    return False


def claim_from_snippet(text: str, n: int = 120) -> str:
    """Short factual claim from a raw snippet (never raw header chrome)."""
    body = strip_snippet_chrome(text)
    if not body:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", body)
    # Also try semicolon / em-dash chunks if sentences fail
    if len(parts) <= 1:
        parts = re.split(r"\s*[|;]\s*", body)
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" -|\t>")
        if is_bad_claim(p):
            continue
        # Prefer spans that look like prose (has a verb-ish lowercase word)
        if not re.search(r"\b[a-z]{3,}\b", p):
            continue
        cand = p[:n].rstrip(" ,;")
        if not is_bad_claim(cand):
            return cand
    # Last resort: sliding windows of ~12 words
    words = body.split()
    for i in range(0, max(0, len(words) - 8)):
        cand = " ".join(words[i : i + 14])[:n].rstrip(" ,;")
        if not is_bad_claim(cand) and re.search(r"\b[a-z]{3,}\b", cand):
            return cand
    return ""


def evidence_from_snippet(text: str, n: int = 200) -> str:
    body = strip_snippet_chrome(text)
    if not body:
        return ""
    # Prefer claim-quality head, else first non-junk window
    c = claim_from_snippet(text, min(n, 140))
    if c:
        # Extend a bit for evidence
        idx = body.lower().find(c[:40].lower())
        if idx >= 0:
            return body[idx : idx + n].rstrip(" ,;")
        return c
    words = body.split()
    for i in range(0, max(0, len(words) - 10)):
        cand = " ".join(words[i : i + 30])[:n]
        if not is_bad_claim(cand[:80]):
            return cand.rstrip(" ,;")
    return ""
