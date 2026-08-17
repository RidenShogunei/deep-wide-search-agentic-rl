"""Strict JSON schemas for Main/Sub multi-agent protocol."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union


@dataclass
class SpawnJob:
    goal: str
    budget: str | int = "3"

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "budget": self.budget}


@dataclass
class ActionAnswer:
    action: str = "ANSWER"
    answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"action": "ANSWER", "answer": self.answer}


@dataclass
class ActionSpawn:
    action: str = "SPAWN"
    jobs: list[SpawnJob] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"action": "SPAWN", "jobs": [j.to_dict() for j in self.jobs]}


MainAction = Union[ActionAnswer, ActionSpawn]


@dataclass
class SubReport:
    claims: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    # fenced block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # first balanced-ish object
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        chunk = text[start : end + 1]
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            # try relaxing trailing commas
            relaxed = re.sub(r",\s*}", "}", chunk)
            relaxed = re.sub(r",\s*]", "]", relaxed)
            try:
                return json.loads(relaxed)
            except json.JSONDecodeError:
                return None
    return None


def parse_main_action(text: str) -> MainAction:
    obj = _extract_json_object(text) or {}
    action = str(obj.get("action", "")).upper()
    if action == "ANSWER" or ("answer" in obj and action != "SPAWN"):
        return ActionAnswer(answer=str(obj.get("answer", "")).strip())
    if action == "SPAWN":
        jobs_raw = obj.get("jobs") or []
        jobs: list[SpawnJob] = []
        for j in jobs_raw:
            if isinstance(j, dict):
                jobs.append(
                    SpawnJob(
                        goal=str(j.get("goal", "")).strip(),
                        budget=j.get("budget", "3"),
                    )
                )
            elif isinstance(j, str):
                jobs.append(SpawnJob(goal=j.strip(), budget="3"))
        if not jobs:
            # malformed spawn → empty answer fallback later
            return ActionSpawn(jobs=[])
        return ActionSpawn(jobs=jobs)
    # heuristic fallback
    if re.search(r"(?i)\bSPAWN\b", text) and "goal" in text.lower():
        return ActionSpawn(jobs=[SpawnJob(goal=text[:300], budget="3")])
    return ActionAnswer(answer=text.strip()[:500])


def parse_sub_report(text: str) -> SubReport:
    cleaned = (text or "").strip()
    # Never treat a tool call as a report body.
    if "<tool_call>" in cleaned or cleaned.startswith("[tool:"):
        # Prefer JSON after the junk if any; else empty (caller may retry).
        obj = _extract_json_object(cleaned) or {}
        if not obj.get("claims") and not obj.get("evidence"):
            return SubReport(claims=[], evidence=[], sources=[])
    else:
        obj = _extract_json_object(cleaned) or {}

    claims = obj.get("claims") or []
    evidence = obj.get("evidence") or []
    sources = obj.get("sources") or []
    if isinstance(claims, str):
        claims = [claims]
    if isinstance(evidence, str):
        evidence = [evidence]
    if isinstance(sources, str):
        sources = [sources]

    def _clean_line(x: Any) -> str:
        s = str(x).strip()
        s = re.sub(r"<tool_call>[\s\S]*?</tool_call>", " ", s)
        s = re.sub(r"\[tool:[^\]]+\]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s[:400]

    claims = [_clean_line(c) for c in claims if _clean_line(c)]
    evidence = [_clean_line(e) for e in evidence if _clean_line(e)]
    sources = [str(s).strip() for s in sources if str(s).strip()][:8]

    if not claims and not evidence:
        # Only fallback to raw text when it is not tool-shaped.
        if cleaned and "<tool_call>" not in cleaned and not cleaned.startswith("[tool:"):
            claims = [cleaned[:400]]
    return SubReport(claims=claims, evidence=evidence, sources=sources)


MAIN_SYSTEM_PROMPT = """You are the Main Planner for a deep-search system.
You never call search tools yourself. You either:
1) SPAWN one or more Sub agents with concrete goals and budgets, or
2) ANSWER when you have enough reports.

You receive SearchState with unknown_constraints and hypotheses.
- SPAWN goals must target an unknown constraint or verify a hypothesis (bridge entity).
- Prefer multi-hop: first discover entities, then verify constraints against them.
- Do not SPAWN a goal that is just a paste of the full question.

Always reply with a single JSON object, no markdown:
{"action":"SPAWN","jobs":[{"goal":"...","budget":"4"}]}
or
{"action":"ANSWER","answer":"..."}

When ANSWERing:
- Give a succinct final answer (span-like), not a page title dump.
- Never answer with "Advanced search", "date:", "author:", or "---" metadata chrome.
- Never answer with phrases like "Candidate entity", "under investigation", or a restatement of the question.
- Prefer a concrete name/title/number supported by Sub claims+evidence.
""".strip()


SUB_SYSTEM_PROMPT = """You are a Sub Executor for deep search.
You may call the search tool using:
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>

Rules:
- Translate the Goal into concise keyword/search-engine queries. Do NOT paste the Goal verbatim as the query.
- Use search only via <tool_call>...</tool_call>. Never invent tool results.
- Do NOT call get_document (main-eval protocol is search-only; each hit is a 512-token snippet).
- When finished, output ONLY one JSON report object (no markdown, no tool calls, no dialogue):
{"claims":["short factual finding",...],"evidence":["supporting quote",...],"sources":["docid",...]}
- claims must be short plain facts (usually under ~20 words). Never use page titles, "date:", "author:", "---", or "Advanced search" chrome as claims.
""".strip()


SUB_SYSTEM_PROMPT_MULTIHOP = """You are a Sub Executor for multi-hop deep search.
You may call the search tool using:
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>

Multi-hop procedure:
1) Explore: issue short constraint queries (distinctive phrases, years, roles). NEVER paste the Goal/question.
2) From snippets, propose candidate bridge entities (names, titles, orgs).
3) Entity hop: later queries MUST include a candidate entity string from SearchState.hypotheses (or newly found in snippets).
4) Verify constraints against those entities, then report.

Rules:
- Use search only via <tool_call>...</tool_call>. Never invent tool results.
- Do NOT call get_document (main-eval is search-only; snippets are 512 tokens).
- When finished, output ONLY one JSON report:
{"claims":["short factual finding",...],"evidence":["supporting quote",...],"sources":["docid",...]}
- Prefer claims that name candidate entities. No title/date/author/"---" chrome.
""".strip()


SUB_SYSTEM_PROMPT_GETDOC = """You are a Sub Executor for deep search.
You may call tools using:
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>
<tool_call>{"name":"get_document","arguments":{"docid":"..."}}</tool_call>

Rules:
- Translate the Goal into concise keyword queries. Do NOT paste the Goal verbatim as the query.
- After search, if a hit looks relevant, call get_document on its docid to read beyond the snippet.
- Use tools only via <tool_call>...</tool_call>. Never invent tool results.
- When finished, output ONLY one JSON report object (no markdown, no tool calls):
{"claims":["short factual finding",...],"evidence":["supporting quote",...],"sources":["docid",...]}
- claims must be short plain facts. Never use title/date/author/"---" chrome as claims.
""".strip()


SUB_SYSTEM_PROMPT_MULTIHOP_GETDOC = """You are a Sub Executor for multi-hop deep search.
You may call tools using:
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>
<tool_call>{"name":"get_document","arguments":{"docid":"..."}}</tool_call>

Multi-hop procedure:
1) Explore: short constraint queries. NEVER paste the Goal/question.
2) From snippets, propose candidate bridge entities.
3) Prefer get_document on promising docids when snippets lack the needed fact.
4) Entity hop: later queries MUST include a candidate entity from SearchState.hypotheses.
5) Verify constraints, then report.

Rules:
- Use tools only via <tool_call>...</tool_call>. Never invent tool results.
- When finished, output ONLY one JSON report:
{"claims":["short factual finding",...],"evidence":["supporting quote",...],"sources":["docid",...]}
- Prefer claims that name candidate entities. No title/date/author/"---" chrome.
""".strip()


def sub_system_prompt(*, multihop: bool, include_get_document: bool) -> str:
    if include_get_document:
        return (
            SUB_SYSTEM_PROMPT_MULTIHOP_GETDOC
            if multihop
            else SUB_SYSTEM_PROMPT_GETDOC
        )
    return SUB_SYSTEM_PROMPT_MULTIHOP if multihop else SUB_SYSTEM_PROMPT


# Tool obs length is controlled at the tool layer (official: 512 tokens/snippet).
SUB_TOOL_OBS_MAX_CHARS = None
