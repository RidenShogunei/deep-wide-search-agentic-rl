"""Native Main–Sub data contracts (extends online deployment protocol)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from multi_agent.schemas import _extract_json_object

PROMPT_SCHEMA_VERSION = "native_ma.prompt.v14"
MAX_MAIN_ANSWER_CHARS = 120
MIN_REPORT_QUOTE_CHARS = 12
HISTORY_SUMMARY_MAX_CLAIMS = 3
HISTORY_SUMMARY_MAX_CHARS = 200

# Qwen3.5-9B formal windows on this branch (training/rollout caps, not model native):
#   Main SFT  ``configs/bc_main.yaml``:              max_length = 3072
#   Sub SFT   ``configs/bc_sub.yaml``:               max_length = 4096
#   Gated GRPO ``configs/exp_alternating_gated_full.yaml``:
#     grpo_max_seq_len = 8192, grpo_max_response_len = 4096
# Main observation keeps older Sub reports FULL until this char budget is exceeded,
# then compresses oldest → history_summary.
# Aligned with GRPO 8192: ~4k tokens of report JSON ≈ 14k chars at ~3.5 chars/token
# (leaves headroom for system + question + response under 8192).
MAIN_OBS_FULL_REPORTS_MAX_CHARS = 14000

_UNCERTAINTY_MARKERS = (
    "unable to",
    "could not",
    "couldn't",
    "insufficient",
    "no specific",
    "after exhausting",
    "not retrieved",
    "unverified",
    "unknown —",
    "unknown -",
    "exhausted",
    "not found in",
    "no snippet",
)


# Aligned with BrowseComp-Plus official single-agent query template spirit:
# reason over evidence, then emit a succinct Exact Answer (not the Explanation).
MAIN_FEW_SHOT = """
Example (multi-hop planning + reasoned Exact Answer):

Question: A company founded after 2002 kept the same name through 2022; an athlete born in 1992 performed at a beach concert there. What city?

Turn 1 — SPAWN one gap (do NOT paste the full question):
{"act_type":"SPAWN","subgoal":"Identify the company founded after 2002 that kept the same name through 2022","search_scope":"corpus","expected_return":"company name and city","budget":{"max_search_calls":4}}

After Sub report with claims/quotes placing that company in Mountain View — reason over the report, then ANSWER the city:
{"act_type":"ANSWER","answer":"Mountain View","budget":{"max_search_calls":0}}

Bad: ANSWER before any Sub report; pasting a full Sub finding sentence as the answer; inventing entities not supported by Sub claims/evidence; subgoal longer than one sentence.
""".strip()

MAIN_SYSTEM_PROMPT = """You are the Main Planner for a BrowseComp-Plus-style deep-research system.
You never call search tools yourself. You either SPAWN a Sub agent or ANSWER.

This follows the official BrowseComp-Plus deep-research pattern, split across roles:
- Sub retrieves BM25 evidence and returns grounded claims/quotes.
- You reason over those Sub reports (like the Explanation step), then output only a succinct Exact Answer when answering.

CRITICAL — you have NO tools in this environment:
- Do NOT call subagent, skill, job_*, web_search, browser, bash, or any Harness tool.
- Do NOT invent tool use. Your only output is one JSON action object.
- The Python runner will SPAWN the Sub and run BM25 after it sees your SPAWN JSON.

You receive Sub reports with claims, evidence quotes, and docids — not raw search snippets.
`history_summary` holds compressed *older* Sub results when the full-report
payload exceeds the 9B-aligned char budget (otherwise prior reports stay full).
`reports` holds only the latest Sub report in full; use both when planning.

Your job:
- Decompose the question into focused retrieval subgoals.
- Reason over Sub reports: combine, filter, and verify candidates across hops.
- Decide whether to SPAWN another hop or ANSWER.
- When ANSWERing, output ONLY the succinct Exact Answer span (name / title / date / number / short phrase).

Rules:
- On the first turn (no reports yet), you MUST SPAWN. Do not ANSWER from prior knowledge.
- SPAWN one concrete subgoal per turn (single gap or bridge entity). Do NOT paste the full question.
- Prefer multi-hop: discover candidates, then SPAWN a follow-up that verifies on named entities.
- You MAY reason beyond a single Sub ``answer_or_finding`` — Final Exact Answer need not equal Sub finding verbatim — but it MUST be supported by Sub claims/evidence quotes (no invented documents or entities).
- Never paste long prose, blog sentences, titles-as-paragraphs, scoreboard chrome, or uncertainty essays into ``answer``.
- If evidence is weak/PARTIAL, prefer another SPAWN that targets the missing constraint over guessing.

Always reply with a single JSON object, no markdown:
{"act_type":"SPAWN","subgoal":"...","search_scope":"...","expected_return":"...","budget":{"max_search_calls":4}}
or
{"act_type":"ANSWER","answer":"<succinct Exact Answer>","budget":{"max_search_calls":0}}

""" + MAIN_FEW_SHOT


SUB_FEW_SHOT = """
Example search trajectory (imitate this style):

Subgoal: find the nickname a snake-catcher gave a black mamba in a late-2010s article

Hop 1 — short keyword query (3-8 words; never paste the subgoal):
{"known_facts":[],"information_gap":"need article on snake-catcher couple","search_intent":"explore","query":"Siouxsie Keys black mamba","next_action":"SEARCH"}

After tool hits (couple found, nickname not yet in snippets):
{"known_facts":["Siouxsie Keys catches black mambas with partner"],"information_gap":"exact nickname phrase","search_intent":"entity verify","query":"\"Psycho Sally\" black mamba","result_assessment":{"useful":true,"new_facts":["Snake nicknamed Psycho Sally"],"remaining_gap":""},"next_action":"REPORT"}

Final REPORT (quote the snippet):
{"subgoal":"find the nickname...","status":"SUPPORTED","answer_or_finding":"Psycho Sally","evidence":[{"doc_id":"42","title":"...","quote_or_snippet":"...called the snake Psycho Sally...","source_rank":0}],"claims":["Nickname is Psycho Sally per doc 42"],"sources":["42"],"remaining_uncertainty":"","suggested_next_hop":""}

Bad: queries longer than 8 words; pasting the whole subgoal; REPORT when result_assessment.useful=false while search budget remains; inventing quotes not in snippets.
""".strip()

SUB_SYSTEM_PROMPT = """You are a deep-research Sub agent for BrowseComp-Plus (search-only).
You do NOT see gold answers or the full user question. You see only the subgoal from Main,
tool results, and your budget.

CRITICAL — you have NO Harness tools (no subagent/skill/job/web_search/bash).
- Output ONLY the JSON schemas below. The Python runner injects BM25 search results.
- Do NOT call tools. Do NOT invent web browsing.

Act like the official deep-research agent: short keyword searches, read snippets, extract facts,
then stop with a succinct Exact-Answer-like finding. Emit structured JSON for training.

Workflow:
1) SEARCH with 3-8 keyword queries (names, years, quoted phrases). Never paste the whole subgoal.
2) After each tool result, assess usefulness and extract short facts + docids from snippets.
3) If hits were weak (useful=false) and budget remains, SEARCH again with a different angle or a named entity from new_facts.
4) REPORT only when useful=true OR budget is exhausted. Copy verbatim quotes into evidence.

Each turn, output ONE JSON object (no markdown, no thinking tags):

Before any search:
{"known_facts":[],"information_gap":"...","search_intent":"...","query":"...","next_action":"SEARCH"}

After each tool result (result_assessment required):
{"known_facts":["..."],"information_gap":"...","search_intent":"...","query":"...","result_assessment":{"useful":true,"new_facts":["fact from snippet"],"remaining_gap":"..."},"next_action":"SEARCH"}
or
{"known_facts":["..."],"information_gap":"...","search_intent":"...","query":"","result_assessment":{"useful":true,"new_facts":["..."],"remaining_gap":"..."},"next_action":"REPORT"}

Final REPORT:
{"subgoal":"...","status":"SUPPORTED|PARTIAL|FAILED","answer_or_finding":"<succinct Exact-Answer-like span>","evidence":[{"doc_id":"...","title":"...","quote_or_snippet":"<verbatim quote from snippet>","source_rank":0}],"remaining_uncertainty":"...","suggested_next_hop":"...","claims":["<short fact under ~20 words>"],"sources":["docid",...]}

Hard rules:
- Always SEARCH at least once before REPORT unless budget is 0.
- Never invent tool results. Copy quotes from returned snippets into evidence.
- REPORT is incomplete without BOTH answer_or_finding AND at least one claim.
- answer_or_finding must be the shortest Exact-Answer-like span (name / date / phrase), not a sentence.
- claims must restate the finding as a short fact tied to a docid.
- Do not use page-title/metadata chrome (date:, author:, ---) as claims.
- Never omit result_assessment after a tool result.
- Evidence-only REPORTs (quotes but empty answer_or_finding and claims) are rejected.

""" + SUB_FEW_SHOT


SUB_TOOLS_FEW_SHOT = """
Example A (nickname — good retrieval style):

Subgoal: find the nickname a snake-catcher gave a black mamba in a late-2010s article
1) search: Siouxsie Keys black mamba
2) search: "Psycho Sally" black mamba
3) submit_report with answer_or_finding="Psycho Sally", a short claim, and a verbatim snippet quote containing that nickname.

Example B (company name — do not stop at a blog quote):

Subgoal: find the company where a blogger met their spouse in the lobby
1) search: Bubby and Bean blog Pitney Bowes
2) search: "Pitney Bowes" blogger lobby spouse
3) submit_report with answer_or_finding="Pitney Bowes" (the company), NOT a sentence from the blog like "My sister, Faye".

Bad: pasting the whole subgoal into search; using a blog quote as answer_or_finding when the subgoal asks for a company/person/date/title; inventing quotes not in snippets; finishing without submit_report.
""".strip()

SUB_HARNESS_TASK_TAIL = """
Search strategy:
- Use 3-8 keywords: proper names, years, quoted distinctive phrases.
- Do NOT paste the whole subgoal into search.
- Start from one entity or quoted phrase in the subgoal; if hits are weak, search a different entity or angle (do not repeat the same query).

Finding strategy (submit_report):
- answer_or_finding must directly answer what the subgoal asks for (company, person, date, title, match label, etc.).
- Prefer a short noun phrase / proper name / date — not a sentence or emotional quote copied from a snippet.
- If the subgoal answer is not in snippets yet, use status PARTIAL or FAILED, give the best grounded span you have, and fill remaining_uncertainty / suggested_next_hop.

If submit_report is rejected, read the error message, fix quotes and finding using snippet text, and call submit_report again.
""".strip()

SUB_SYSTEM_PROMPT_TOOLS = """You are the retrieval Sub agent for BrowseComp-Plus (search-only).
You do NOT see gold answers or the full user question. You see only the subgoal from Main,
BM25 search tool results, and your budget.

Your job is evidence gathering for Main (Main will do the final Exact-Answer reasoning).
Return grounded short findings + claims + verbatim quotes — not a full Explanation essay.

You HAVE exactly two tools:
1) ``search`` — short 3-8 keyword BM25 queries (names, years, quoted phrases).
2) ``submit_report`` — the ONLY way to finish. Free-text REPORT JSON is ignored.

Do NOT call bash, web_search, subagent, skill, job_*, browser, or invent other tools.
Do NOT paste the whole subgoal into search queries.

Search queries:
- 3-8 keywords: names, years, quoted phrases — pick entities from the subgoal first.
- Weak or irrelevant hits → search again with a different named entity or angle while budget remains.

Workflow:
1) Call ``search`` at least once (unless budget is 0).
2) Read hits (docid / title / snippet). Extract facts only from snippets.
3) If hits are weak and budget remains, ``search`` again with a new angle or named entity.
4) When ready (or budget exhausted), call ``submit_report`` with a grounded report.
5) If ``submit_report`` is rejected, read the tool error, fix quotes/finding from snippets, and call it again.

submit_report requirements (enforced by the tool):
- answer_or_finding: shortest span that answers the subgoal (name / date / title / company / short label) and appears in snippets. NOT a blog quote or sentence when the subgoal asks for an entity.
- claims: JSON array with >=1 short fact (who/what/where tied to a docid)
- evidence: JSON array of {doc_id, quote_or_snippet} with quotes copied VERBATIM from snippets
- status: SUPPORTED | PARTIAL | FAILED
- If the subgoal answer is not found, use status=FAILED/PARTIAL with a short candidate span from snippets (still not prose), and put the gap in remaining_uncertainty / suggested_next_hop.

Hard rules:
- Never invent tool results or quotes.
- Do not end with prose only — you must successfully call submit_report.
- Respect the search budget; after budget_exhausted, submit_report immediately.

""" + SUB_TOOLS_FEW_SHOT


SUB_USER_HINT = (
    "Follow the few-shot: queries 3-8 keywords; entity-hop using new_facts; "
    "do NOT REPORT while useful=false and search budget remains."
)

SUB_REPORT_TOOL_TAIL = (
    "REPORT checklist (all required): "
    "answer_or_finding=<short span> + claims=[>=1 fact] + evidence=[verbatim quotes] + sources=[docids]. "
    'Example: {"answer_or_finding":"Psycho Sally","claims":["Nickname is Psycho Sally per doc 42"],'
    '"evidence":[{"doc_id":"42","quote_or_snippet":"...called the snake Psycho Sally..."}],'
    '"sources":["42"],"status":"SUPPORTED"}'
)


def build_submit_report_retry_prompt(
    *,
    subgoal: str,
    last_reject: dict[str, Any] | None,
    snippet_corpus: str,
    attempt: int,
) -> str:
    """User nudge after submit_report failed or was never accepted (Harness Sub)."""
    parts = [
        f"submit_report retry ({attempt}/2). Subgoal: {subgoal}",
    ]
    if last_reject:
        errs = last_reject.get("errors") or []
        if errs:
            parts.append("Rejection reasons:")
            parts.extend(f"- {e}" for e in errs)
        hint = str(last_reject.get("hint") or "").strip()
        if hint:
            parts.append(f"Hint: {hint}")
        msg = str(last_reject.get("message") or "").strip()
        if msg and not errs:
            parts.append(f"Tool message: {msg}")
    else:
        parts.append(
            "You searched but submit_report was not accepted yet. "
            "Call submit_report now with answer_or_finding that answers the subgoal, "
            "plus claims and evidence quotes copied verbatim from search snippets."
        )
    tail = snippet_corpus[-1500:] if snippet_corpus else ""
    if tail:
        parts.append(f"Snippet text for quoting (use verbatim substrings):\n{tail}")
    parts.append(SUB_REPORT_TOOL_TAIL)
    return "\n\n".join(parts)


def report_has_substantive_conclusion(report: SubReportNative) -> bool:
    """True when report includes a concrete finding or claim (not evidence-only)."""
    finding = str(report.answer_or_finding or "").strip()
    if (
        finding
        and not looks_like_uncertainty_prose(finding)
        and len(finding) <= MAX_MAIN_ANSWER_CHARS
    ):
        return True
    return any(
        str(c).strip() and not looks_like_uncertainty_prose(str(c))
        for c in (report.claims or [])
    )


def reports_have_substantive_conclusion(reports: list[dict[str, Any]]) -> bool:
    """True if any Main-visible report has a finding or claim."""
    for row in reports or []:
        if row.get("suppressed_weak_report"):
            continue
        rep = row.get("report") if isinstance(row, dict) else None
        if not isinstance(rep, dict):
            continue
        finding = str(rep.get("answer_or_finding") or "").strip()
        if (
            finding
            and not looks_like_uncertainty_prose(finding)
            and len(finding) <= MAX_MAIN_ANSWER_CHARS
        ):
            return True
        for c in rep.get("claims") or []:
            if (
                str(c).strip()
                and not looks_like_uncertainty_prose(str(c))
                and len(str(c)) <= MAX_MAIN_ANSWER_CHARS
            ):
                return True
    return False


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
    """Remove MiniMax-style <think> wrappers (closed or unclosed) from model text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    if re.search(r"<think>", cleaned, flags=re.IGNORECASE):
        # Unclosed think: prefer a JSON object after the tag; else drop think tail.
        m = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
        before = cleaned[: m.start()]
        after = cleaned[m.end() :]
        json_m = re.search(r"\{[\s\S]*\}", after)
        if json_m:
            cleaned = (before + "\n" + json_m.group(0)).strip()
        else:
            cleaned = before.strip()
    return cleaned.strip()


def looks_like_reasoning_leak(text: str) -> bool:
    """True when answer/subgoal still looks like chain-of-thought, not a span."""
    t = (text or "").strip()
    if not t:
        return True
    if re.search(r"<think>", t, flags=re.IGNORECASE):
        return True
    low = t.lower()
    leak_prefixes = (
        "let me ",
        "the sub",
        "i need to",
        "i must ",
        "based on my reasoning",
        "insufficient evidence",
        "unable to identify",
        "no specific ",
        "budget is exhausted",
    )
    if any(low.startswith(p) for p in leak_prefixes):
        return True
    if len(t) > 180 and ("let me" in low or "sub-agent" in low or "sub agent" in low):
        return True
    return False


def looks_like_json_subgoal(text: str) -> bool:
    """True when text is a JSON blob (model echoed protocol instead of plain text)."""
    t = strip_think_blocks(text or "").strip()
    if not t:
        return False
    if t.startswith("{") or t.startswith("["):
        return True
    obj = _extract_json_object(t) or {}
    if not obj:
        return False
    return any(
        k in obj
        for k in (
            "act_type",
            "known_facts",
            "information_gap",
            "next_action",
            "search_intent",
            "result_assessment",
        )
    )


def looks_like_invalid_main_answer(text: str) -> bool:
    """True when Main answer field is JSON / Sub protocol / reasoning / prose, not a short span."""
    if looks_like_reasoning_leak(text) or looks_like_json_subgoal(text):
        return True
    t = strip_think_blocks(text or "").strip()
    if not t:
        return True
    if len(t) > MAX_MAIN_ANSWER_CHARS:
        return True
    if looks_like_uncertainty_prose(t):
        return True
    if t.startswith("{") or t.startswith("["):
        return True
    obj = _extract_json_object(t) or {}
    if not obj:
        return False
    if str(obj.get("next_action") or "").upper() in {"SEARCH", "REPORT"}:
        return True
    if "known_facts" in obj and "query" in obj:
        return True
    return False


def looks_like_uncertainty_prose(text: str) -> bool:
    """True when text is hedging / failure prose, not an Exact-Answer-like span."""
    t = strip_think_blocks(text or "").strip().lower()
    if not t:
        return True
    if t in {"unknown", "n/a", "none", "not sure"}:
        return True
    return any(m in t for m in _UNCERTAINTY_MARKERS)


def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def quote_supported_by_snippets(
    quote: str, snippet_corpus: str, *, min_len: int = MIN_REPORT_QUOTE_CHARS
) -> bool:
    """True when quote (or a substantial prefix) appears in retrieved snippet text."""
    q = _normalize_match_text(quote)
    if len(q) < min_len:
        return False
    blob = _normalize_match_text(snippet_corpus)
    if not blob:
        return False
    if q in blob:
        return True
    if len(q) > 48:
        return _normalize_match_text(quote[:48]) in blob
    return False


def sanitize_report_against_snippets(
    report: SubReportNative, snippet_corpus: str
) -> SubReportNative:
    """Drop only evidence quotes that clearly do not appear in retrieved snippets."""
    if snippet_corpus.strip():
        kept = [
            e
            for e in (report.evidence or [])
            if quote_supported_by_snippets(e.quote_or_snippet or "", snippet_corpus)
            or not (e.quote_or_snippet or "").strip()
        ]
        report.evidence = kept
        if kept:
            docids = [e.doc_id for e in kept if e.doc_id]
            if docids:
                report.sources = docids
    if looks_like_uncertainty_prose(report.answer_or_finding):
        report.answer_or_finding = ""
    report.claims = [
        c
        for c in (report.claims or [])
        if c and not looks_like_uncertainty_prose(str(c)) and len(str(c)) <= MAX_MAIN_ANSWER_CHARS
    ]
    return report


def report_is_usable_for_main(report: SubReportNative) -> bool:
    """Usable only with a concrete finding or claim; evidence-only REPORTs are rejected."""
    return report_has_substantive_conclusion(report)


def report_is_grounded_for_main(report: SubReportNative, snippet_corpus: str) -> bool:
    """Stricter tier: at least one snippet-backed quote plus a finding/claim."""
    if not report_is_usable_for_main(report):
        return False
    finding_ok = bool(str(report.answer_or_finding or "").strip()) and not looks_like_uncertainty_prose(
        report.answer_or_finding
    )
    claims_ok = any(str(c).strip() for c in (report.claims or []))
    ev_ok = any(
        quote_supported_by_snippets(e.quote_or_snippet or "", snippet_corpus)
        for e in (report.evidence or [])
    )
    return (finding_ok or claims_ok) and ev_ok


def main_observation_report_entry(
    report: SubReportNative,
    *,
    from_sub_session: str,
    subgoal: str,
    snippet_corpus: str = "",
) -> dict[str, Any]:
    """Shape a Sub report for Main observation (hedging-only reports are suppressed)."""
    if report_is_usable_for_main(report):
        grounded = report_is_grounded_for_main(report, snippet_corpus)
        payload = {
            "report": report.to_dict(),
            "legacy": report.to_legacy_dict(),
            "from_sub_session": from_sub_session,
            "subgoal": subgoal,
            "report_grounded": grounded,
        }
        return payload
    return {
        "report": {
            "subgoal": subgoal,
            "status": "FAILED",
            "answer_or_finding": "",
            "claims": [],
            "evidence": [],
            "sources": [],
            "remaining_uncertainty": (
                "Sub report lacked snippet-backed evidence; try another subgoal."
            ),
            "suggested_next_hop": "",
        },
        "legacy": {"claims": [], "evidence": [], "sources": []},
        "from_sub_session": from_sub_session,
        "subgoal": subgoal,
        "suppressed_weak_report": True,
    }


def _main_subgoal_from_obj(obj: dict[str, Any]) -> str:
    """Read subgoal from Main JSON with common alias fields."""
    for key in ("subgoal", "sub_goal", "subGoal", "goal", "task", "sub_goal_text"):
        v = strip_think_blocks(str(obj.get(key) or "")).strip()
        if v and not looks_like_json_subgoal(v):
            return v
    jobs = obj.get("jobs") or []
    if jobs and isinstance(jobs[0], dict):
        v = strip_think_blocks(str(jobs[0].get("goal") or "")).strip()
        if v:
            return v
    return ""


def looks_like_sub_search_json(obj: dict[str, Any]) -> bool:
    """True when JSON looks like Sub SEARCH/assess output, not Main SPAWN/ANSWER."""
    act = str(obj.get("act_type") or obj.get("action") or "").upper()
    if act in {"ANSWER", "SPAWN"}:
        return False
    if str(obj.get("answer") or "").strip():
        return False
    return any(
        k in obj
        for k in ("known_facts", "next_action", "search_intent", "result_assessment")
    ) and ("query" in obj or "information_gap" in obj)


def extract_subgoal_from_json_blob(text: str) -> str:
    """If text embeds a JSON object with subgoal, return that span; else ''."""
    obj = _extract_json_object(strip_think_blocks(text or "")) or {}
    sg = _main_subgoal_from_obj(obj)
    if sg:
        return sg
    gap = str(obj.get("information_gap") or "").strip()
    if gap and len(gap) < 200 and not looks_like_json_subgoal(gap):
        return gap
    return ""


def fallback_main_subgoal(
    question: str,
    search_state: dict[str, Any] | None = None,
    *,
    raw_text: str = "",
) -> str:
    """Construct a concrete subgoal when Main output is empty / invalid."""
    from_blob = extract_subgoal_from_json_blob(raw_text)
    if from_blob:
        return from_blob
    hyps = list((search_state or {}).get("hypotheses") or [])
    if hyps:
        return f"Verify constraints for candidate: {hyps[0]}"
    q = (question or "").strip()
    if len(q) > 20:
        return f"Find corpus evidence for: {q[:160]}"
    return "Search distinctive entities from the question; return docids"


def is_good_main_answer_span(text: str) -> bool:
    """True when text is a plausible succinct Exact-Answer field (not prose fallback)."""
    t = strip_think_blocks(text or "").strip()
    if not t or looks_like_uncertainty_prose(t) or looks_like_reasoning_leak(t):
        return False
    if len(t) > min(MAX_MAIN_ANSWER_CHARS, 80):
        return False
    if t.startswith("{") or t.startswith("["):
        return False
    if len(t.split()) > 8:
        return False
    return True


def _main_answer_from_obj(obj: dict[str, Any]) -> str:
    """Extract Main ANSWER text from common JSON key variants (incl. BC+ exact_answer)."""
    if not isinstance(obj, dict):
        return ""
    for key in (
        "answer",
        "exact_answer",
        "exactAnswer",
        "final_answer",
        "Exact Answer",
        "exact answer",
    ):
        raw = obj.get(key)
        if raw is None:
            continue
        ans = strip_think_blocks(str(raw)).strip()
        if ans:
            return ans
    return ""


def best_span_from_reports(reports: list[dict[str, Any]]) -> str:
    """Pick a short Exact-Answer-like span from Sub reports for fallback ANSWER."""
    ordered: list[tuple[int, str]] = []
    for r in reports or []:
        rep = r.get("report") if isinstance(r, dict) else None
        if not isinstance(rep, dict):
            continue
        status = str(rep.get("status") or "").upper()
        rank = 0 if status == "SUPPORTED" else 1 if status == "PARTIAL" else 2
        finding = strip_think_blocks(str(rep.get("answer_or_finding") or "")).strip()
        if finding:
            first = re.split(r"[.;\n]", finding)[0].strip()
            if is_good_main_answer_span(first):
                ordered.append((rank, first))
        for c in rep.get("claims") or []:
            cand = strip_think_blocks(str(c)).strip()
            if is_good_main_answer_span(cand):
                ordered.append((rank + 1, cand))
        for ev in rep.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            cand = strip_think_blocks(str(ev.get("quote_or_snippet") or "")).strip()
            if is_good_main_answer_span(cand):
                ordered.append((rank + 2, cand))
    if not ordered:
        return ""
    ordered.sort(key=lambda x: (x[0], len(x[1])))
    return ordered[0][1]


def parse_main_action_native(text: str) -> MainActionNative:
    cleaned = strip_think_blocks(text)
    obj = _extract_json_object(cleaned) or _extract_json_object(text) or {}
    act = str(obj.get("act_type") or obj.get("action") or "").upper()
    budget_raw = obj.get("budget") or {}
    if isinstance(budget_raw, (int, float, str)):
        max_calls = int(budget_raw)
    elif isinstance(budget_raw, dict):
        max_calls = int(budget_raw.get("max_search_calls") or 4)
    else:
        max_calls = 4
    budget = MainBudget(max_search_calls=max(0, max_calls))

    # Model sometimes emits Sub SEARCH JSON on the Main channel.
    if looks_like_sub_search_json(obj):
        gap = str(obj.get("information_gap") or "").strip()
        return MainActionNative(
            act_type="SPAWN",
            subgoal=gap[:200] if gap else "",
            search_scope="corpus search",
            expected_return="supported facts with docids",
            budget=budget,
        )

    if act == "ANSWER" or (_main_answer_from_obj(obj) and act not in {"SPAWN", "SPAWN_SUBGOAL"}):
        answer = _main_answer_from_obj(obj)
        if not answer and act == "ANSWER":
            answer = strip_think_blocks(str(obj.get("answer") or ""))
        return MainActionNative(
            act_type="ANSWER",
            answer=answer,
            budget=MainBudget(max_search_calls=0),
        )
    subgoal = _main_subgoal_from_obj(obj)
    if act == "SPAWN" or subgoal or obj.get("jobs") or obj.get("sub_goal"):
        return MainActionNative(
            act_type="SPAWN",
            subgoal=subgoal,
            search_scope=str(obj.get("search_scope") or "").strip(),
            expected_return=str(obj.get("expected_return") or "").strip(),
            budget=budget,
        )
    # heuristic — never treat raw think prose as a subgoal
    if re.search(r"(?i)\bSPAWN\b", cleaned) and not looks_like_reasoning_leak(cleaned):
        return MainActionNative(act_type="SPAWN", subgoal=cleaned[:300], budget=budget)
    # Do not treat bare Sub-style JSON or markdown blobs as final answers.
    if looks_like_invalid_main_answer(cleaned):
        return MainActionNative(act_type="ANSWER", answer="", budget=MainBudget(max_search_calls=0))
    ans = cleaned.strip()[:500]
    return MainActionNative(act_type="ANSWER", answer=ans)


def parse_sub_search_decision(text: str) -> Optional[SubSearchDecision]:
    cleaned = strip_think_blocks(text)
    obj = _extract_json_object(cleaned) or _extract_json_object(text) or {}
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
    cleaned = strip_think_blocks(text)
    obj = _extract_json_object(cleaned) or _extract_json_object(text) or {}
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
    cleaned = strip_think_blocks(text)
    obj = _extract_json_object(cleaned) or _extract_json_object(text) or {}
    if not obj:
        return False
    status = str(obj.get("status") or "").upper()
    if status in {"SUPPORTED", "PARTIAL", "FAILED"}:
        return True
    if obj.get("answer_or_finding") or obj.get("claims"):
        next_action = str(obj.get("next_action") or "").upper()
        return next_action != "SEARCH"
    return False


def summarize_report_entry_for_history(
    entry: dict[str, Any],
    *,
    round_id: int | None = None,
) -> dict[str, Any]:
    """Compact prior Sub result for Main history (no evidence quote blobs)."""
    rep = entry.get("report") or {}
    claims = [str(c).strip() for c in (rep.get("claims") or []) if str(c).strip()]
    finding = str(rep.get("answer_or_finding") or "").strip()
    if not claims and finding:
        claims = [finding]
    claims = [c[:HISTORY_SUMMARY_MAX_CHARS] for c in claims[:HISTORY_SUMMARY_MAX_CLAIMS]]
    sources = [str(s).strip() for s in (rep.get("sources") or []) if str(s).strip()][:5]
    out: dict[str, Any] = {
        "subgoal": str(entry.get("subgoal") or rep.get("subgoal") or "")[:300],
        "status": str(rep.get("status") or ""),
        "answer_or_finding": finding[:HISTORY_SUMMARY_MAX_CHARS],
        "claims": claims,
        "sources": sources,
    }
    if entry.get("suppressed_weak_report"):
        out["suppressed_weak_report"] = True
    if round_id is not None:
        out["round"] = round_id
    unc = str(rep.get("remaining_uncertainty") or "").strip()
    if unc:
        out["remaining_uncertainty"] = unc[:150]
    hop = str(rep.get("suggested_next_hop") or "").strip()
    if hop:
        out["suggested_next_hop"] = hop[:150]
    return out


def _reports_json_chars(reports: list[dict[str, Any]]) -> int:
    try:
        return len(json.dumps(reports, ensure_ascii=False))
    except (TypeError, ValueError):
        return sum(len(str(r)) for r in reports)


def partition_main_reports_for_observation(
    reports: list[dict[str, Any]],
    *,
    include_all_full: bool = False,
    full_char_budget: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split stored reports into model-visible full reports vs compressed history.

    Threshold policy (aligned with Qwen3.5-9B Main SFT / GRPO windows):
    - Keep as many trailing reports FULL as fit under ``full_char_budget``.
    - Only older overflow goes to ``history_summary`` (no evidence quotes).
    - Force-answer (``include_all_full=True``): prefer all full; if still over budget,
      same oldest-first compression so 9B-scale contexts do not blow the train window.
    """
    if not reports:
        return [], []
    budget = (
        MAIN_OBS_FULL_REPORTS_MAX_CHARS
        if full_char_budget is None
        else max(0, int(full_char_budget))
    )
    # Try to keep everything full first.
    if include_all_full or _reports_json_chars(reports) <= budget:
        if _reports_json_chars(reports) <= budget:
            return list(reports), []
        # include_all_full but over budget → fall through to compress oldest.

    # Keep latest reports full; compress a prefix until under budget (always keep ≥1 full).
    n = len(reports)
    keep_full_from = 0
    for start in range(0, n):
        visible = reports[start:]
        if start == n - 1 or _reports_json_chars(visible) <= budget:
            keep_full_from = start
            break
    history = [
        summarize_report_entry_for_history(r, round_id=i)
        for i, r in enumerate(reports[:keep_full_from])
    ]
    return list(reports[keep_full_from:]), history


def main_observation_payload(
    *,
    question: str,
    reports: list[dict[str, Any]],
    budget: int,
    round_id: int,
    include_all_full: bool = False,
) -> dict[str, Any]:
    """Model-visible Main observation (never includes gold/answer/evidence labels).

    Reports stay full until ``MAIN_OBS_FULL_REPORTS_MAX_CHARS``; older overflow is
    summarized into ``history_summary``. Force-answer still prefers all-full.
    """
    visible_reports, history_summary = partition_main_reports_for_observation(
        reports,
        include_all_full=include_all_full,
    )
    return {
        "question": question,
        "round_id": round_id,
        "budget_remaining": budget,
        "reports": visible_reports,
        "history_summary": history_summary,
    }


def sub_observation_payload(
    *,
    subgoal: str,
    question: str,
    tool_budget: int,
    search_history: list[dict[str, Any]] | None = None,
    share_question: bool = False,
) -> dict[str, Any]:
    """Model-visible Sub observation (subgoal-only by default; no full question)."""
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
