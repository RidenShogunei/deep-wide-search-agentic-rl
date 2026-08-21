"""Native Main–Sub data contracts (extends online deployment protocol)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from multi_agent.schemas import _extract_json_object

PROMPT_SCHEMA_VERSION = "native_ma.prompt.v1"


MAIN_SYSTEM_PROMPT = """You are the Main Planner for a deep-search system.
You never call search tools yourself. You either SPAWN a Sub agent or ANSWER.

Rules:
- On the first turn (no reports yet), you MUST SPAWN. Do not ANSWER from prior knowledge.
- SPAWN with a concrete subgoal that targets one information gap.
- Prefer multi-hop: discover entities, then verify constraints.
- Do not paste the full question as the subgoal.
- After reading Sub reports, either SPAWN another focused subgoal or ANSWER.
- ANSWER only using facts supported by Sub reports. Never invent document contents.

Always reply with a single JSON object, no markdown:
{"act_type":"SPAWN","subgoal":"...","search_scope":"...","expected_return":"...","budget":{"max_search_calls":3}}
or
{"act_type":"ANSWER","answer":"...","budget":{"max_search_calls":0}}
""".strip()


SUB_SYSTEM_PROMPT = """You are a Sub Executor for multi-hop deep search.
You do NOT see gold answers or gold documents. You only see the subgoal and allowed context.

Each turn, output ONE JSON object (no markdown) in one of these forms:

First SEARCH (before any tool result):
{"known_facts":[],"information_gap":"...","search_intent":"...","query":"...","next_action":"SEARCH"}

After EVERY tool result, you MUST include result_assessment, then SEARCH or REPORT:
{"known_facts":["..."],"information_gap":"...","search_intent":"...","query":"...","result_assessment":{"useful":true,"new_facts":["..."],"remaining_gap":"..."},"next_action":"SEARCH"}
or
{"known_facts":["..."],"information_gap":"...","search_intent":"...","query":"","result_assessment":{"useful":true,"new_facts":["..."],"remaining_gap":"..."},"next_action":"REPORT"}

Final REPORT (when finished; also allowed as a standalone object):
{"subgoal":"...","status":"SUPPORTED|PARTIAL|FAILED","answer_or_finding":"...","evidence":[{"doc_id":"...","title":"...","quote_or_snippet":"...","source_rank":0}],"remaining_uncertainty":"...","suggested_next_hop":"...","claims":["..."],"sources":["docid",...]}

Rules:
- Always run at least one SEARCH before REPORT unless the tool budget is already 0.
- Translate the subgoal into concise keyword queries. Do NOT paste the subgoal verbatim as the query.
- Only use facts from tool results.
- Prefer short factual claims; no title/date/author chrome as claims.
- Never omit result_assessment after a tool result.
""".strip()


@dataclass
class MainBudget:
    max_search_calls: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {"max_search_calls": int(self.max_search_calls)}


@dataclass
class MainActionNative:
    act_type: str  # SPAWN | ANSWER
    subgoal: str = ""
    search_scope: str = ""
    expected_return: str = ""
    budget: MainBudget = field(default_factory=MainBudget)
    answer: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "act_type": self.act_type,
            "budget": self.budget.to_dict(),
        }
        if self.act_type == "SPAWN":
            d.update(
                {
                    "subgoal": self.subgoal,
                    "search_scope": self.search_scope,
                    "expected_return": self.expected_return,
                }
            )
        else:
            d["answer"] = self.answer
        return d

    def to_legacy_dict(self) -> dict[str, Any]:
        if self.act_type == "ANSWER":
            return {"action": "ANSWER", "answer": self.answer}
        return {
            "action": "SPAWN",
            "jobs": [
                {
                    "goal": self.subgoal,
                    "budget": str(self.budget.max_search_calls),
                }
            ],
        }


@dataclass
class ResultAssessment:
    useful: bool = False
    new_facts: list[str] = field(default_factory=list)
    remaining_gap: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubSearchDecision:
    known_facts: list[str] = field(default_factory=list)
    information_gap: str = ""
    search_intent: str = ""
    query: str = ""
    result_assessment: Optional[ResultAssessment] = None
    next_action: str = "SEARCH"  # SEARCH | REPORT

    def to_dict(self) -> dict[str, Any]:
        d = {
            "known_facts": self.known_facts,
            "information_gap": self.information_gap,
            "search_intent": self.search_intent,
            "query": self.query,
            "next_action": self.next_action,
        }
        if self.result_assessment is not None:
            d["result_assessment"] = self.result_assessment.to_dict()
        return d


@dataclass
class EvidenceItem:
    doc_id: str = ""
    title: str = ""
    quote_or_snippet: str = ""
    source_rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubReportNative:
    subgoal: str = ""
    status: str = "PARTIAL"  # SUPPORTED | PARTIAL | FAILED
    answer_or_finding: str = ""
    evidence: list[EvidenceItem] = field(default_factory=list)
    remaining_uncertainty: str = ""
    suggested_next_hop: str = ""
    claims: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subgoal": self.subgoal,
            "status": self.status,
            "answer_or_finding": self.answer_or_finding,
            "evidence": [e.to_dict() for e in self.evidence],
            "remaining_uncertainty": self.remaining_uncertainty,
            "suggested_next_hop": self.suggested_next_hop,
            "claims": self.claims,
            "sources": self.sources,
        }

    def to_legacy_dict(self) -> dict[str, Any]:
        claims = self.claims or (
            [self.answer_or_finding] if self.answer_or_finding else []
        )
        evidence = [
            e.quote_or_snippet for e in self.evidence if e.quote_or_snippet
        ]
        sources = self.sources or [e.doc_id for e in self.evidence if e.doc_id]
        return {"claims": claims, "evidence": evidence, "sources": sources}


def strip_think_blocks(text: str) -> str:
    """Remove MiniMax-style <think>...</think> wrappers from model text."""
    if not text:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


def parse_main_action_native(text: str) -> MainActionNative:
    cleaned = strip_think_blocks(text)
    obj = _extract_json_object(cleaned) or _extract_json_object(text) or {}
    act = str(obj.get("act_type") or obj.get("action") or "").upper()
    budget_raw = obj.get("budget") or {}
    if isinstance(budget_raw, (int, float, str)):
        max_calls = int(budget_raw)
    elif isinstance(budget_raw, dict):
        max_calls = int(budget_raw.get("max_search_calls") or 3)
    else:
        max_calls = 3
    budget = MainBudget(max_search_calls=max(0, max_calls))

    if act == "ANSWER" or ("answer" in obj and act != "SPAWN"):
        return MainActionNative(
            act_type="ANSWER",
            answer=strip_think_blocks(str(obj.get("answer") or "")),
            budget=MainBudget(max_search_calls=0),
        )
    if act == "SPAWN" or obj.get("subgoal") or obj.get("jobs"):
        subgoal = str(obj.get("subgoal") or "").strip()
        if not subgoal:
            jobs = obj.get("jobs") or []
            if jobs and isinstance(jobs[0], dict):
                subgoal = str(jobs[0].get("goal") or "").strip()
                if "budget" in jobs[0]:
                    try:
                        budget = MainBudget(max_search_calls=int(jobs[0]["budget"]))
                    except Exception:
                        pass
        return MainActionNative(
            act_type="SPAWN",
            subgoal=subgoal,
            search_scope=str(obj.get("search_scope") or "").strip(),
            expected_return=str(obj.get("expected_return") or "").strip(),
            budget=budget,
        )
    # heuristic
    if re.search(r"(?i)\bSPAWN\b", text):
        return MainActionNative(act_type="SPAWN", subgoal=text[:300], budget=budget)
    return MainActionNative(act_type="ANSWER", answer=text.strip()[:500])


def parse_sub_search_decision(text: str) -> Optional[SubSearchDecision]:
    obj = _extract_json_object(text) or {}
    next_action = str(obj.get("next_action") or "").upper()
    if next_action not in {"SEARCH", "REPORT"} and not obj.get("query"):
        return None
    if str(obj.get("status") or "").upper() in {"SUPPORTED", "PARTIAL", "FAILED"}:
        # looks like a report
        if not obj.get("query") and next_action != "SEARCH":
            return None
    ra = None
    raw_ra = obj.get("result_assessment")
    if isinstance(raw_ra, dict):
        ra = ResultAssessment(
            useful=bool(raw_ra.get("useful")),
            new_facts=[str(x) for x in (raw_ra.get("new_facts") or [])],
            remaining_gap=str(raw_ra.get("remaining_gap") or ""),
        )
    facts = obj.get("known_facts") or []
    if isinstance(facts, str):
        facts = [facts]
    return SubSearchDecision(
        known_facts=[str(x) for x in facts],
        information_gap=str(obj.get("information_gap") or ""),
        search_intent=str(obj.get("search_intent") or ""),
        query=str(obj.get("query") or "").strip(),
        result_assessment=ra,
        next_action=next_action if next_action in {"SEARCH", "REPORT"} else "SEARCH",
    )


def parse_sub_report_native(text: str, *, default_subgoal: str = "") -> SubReportNative:
    obj = _extract_json_object(text) or {}
    status = str(obj.get("status") or "PARTIAL").upper()
    if status not in {"SUPPORTED", "PARTIAL", "FAILED"}:
        status = "PARTIAL"
    evidence_raw = obj.get("evidence") or []
    evidence: list[EvidenceItem] = []
    if isinstance(evidence_raw, list):
        for i, item in enumerate(evidence_raw):
            if isinstance(item, dict):
                evidence.append(
                    EvidenceItem(
                        doc_id=str(item.get("doc_id") or item.get("docid") or ""),
                        title=str(item.get("title") or ""),
                        quote_or_snippet=str(
                            item.get("quote_or_snippet")
                            or item.get("snippet")
                            or item.get("quote")
                            or ""
                        )[:500],
                        source_rank=int(item.get("source_rank", i)),
                    )
                )
            elif isinstance(item, str):
                evidence.append(
                    EvidenceItem(quote_or_snippet=item[:500], source_rank=i)
                )
    claims = obj.get("claims") or []
    if isinstance(claims, str):
        claims = [claims]
    sources = obj.get("sources") or []
    if isinstance(sources, str):
        sources = [sources]
    finding = str(obj.get("answer_or_finding") or "").strip()
    if not finding and claims:
        finding = str(claims[0])
    if not claims and finding:
        claims = [finding]
    if not sources:
        sources = [e.doc_id for e in evidence if e.doc_id]
    return SubReportNative(
        subgoal=str(obj.get("subgoal") or default_subgoal),
        status=status,
        answer_or_finding=finding,
        evidence=evidence,
        remaining_uncertainty=str(obj.get("remaining_uncertainty") or ""),
        suggested_next_hop=str(obj.get("suggested_next_hop") or ""),
        claims=[str(c).strip() for c in claims if str(c).strip()],
        sources=[str(s).strip() for s in sources if str(s).strip()],
    )


def looks_like_report(text: str) -> bool:
    obj = _extract_json_object(text) or {}
    if not obj:
        return False
    status = str(obj.get("status") or "").upper()
    if status in {"SUPPORTED", "PARTIAL", "FAILED"}:
        return True
    if obj.get("answer_or_finding") or obj.get("claims"):
        next_action = str(obj.get("next_action") or "").upper()
        return next_action != "SEARCH"
    return False


def main_observation_payload(
    *,
    question: str,
    reports: list[dict[str, Any]],
    budget: int,
    round_id: int,
    history_summary: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Model-visible Main observation (never includes gold/answer/evidence labels)."""
    return {
        "question": question,
        "round_id": round_id,
        "budget_remaining": budget,
        "reports": reports,
        "history_summary": history_summary or [],
    }


def sub_observation_payload(
    *,
    subgoal: str,
    question: str,
    tool_budget: int,
    search_history: list[dict[str, Any]] | None = None,
    share_question: bool = True,
) -> dict[str, Any]:
    """Model-visible Sub observation (matches online: question may be shared)."""
    ctx: dict[str, Any] = {
        "subgoal": subgoal,
        "tool_budget_remaining": tool_budget,
        "search_history": search_history or [],
    }
    if share_question:
        ctx["question"] = question
    return ctx


def dumps_user_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
