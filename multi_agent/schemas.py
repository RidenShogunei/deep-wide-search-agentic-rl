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
    obj = _extract_json_object(text) or {}
    claims = obj.get("claims") or []
    evidence = obj.get("evidence") or []
    sources = obj.get("sources") or []
    if isinstance(claims, str):
        claims = [claims]
    if isinstance(evidence, str):
        evidence = [evidence]
    if isinstance(sources, str):
        sources = [sources]
    if not claims and not evidence:
        # fallback: treat whole text as one claim
        claims = [text.strip()[:1000]] if text.strip() else []
    return SubReport(
        claims=[str(c) for c in claims],
        evidence=[str(e) for e in evidence],
        sources=[str(s) for s in sources],
    )


MAIN_SYSTEM_PROMPT = """You are the Main Planner for a deep-search system.
You never call search tools yourself. You either:
1) SPAWN one or more Sub agents with concrete goals and budgets, or
2) ANSWER when you have enough reports.

Always reply with a single JSON object, no markdown:
{"action":"SPAWN","jobs":[{"goal":"...","budget":"3"}]}
or
{"action":"ANSWER","answer":"..."}
""".strip()


SUB_SYSTEM_PROMPT = """You are a Sub Executor for deep search.
You may call tools using:
<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>
<tool_call>{"name":"get_document","arguments":{"docid":"..."}}</tool_call>

When finished, output ONLY a JSON report:
{"claims":["..."],"evidence":["..."],"sources":["docid_or_url",...]}
""".strip()
