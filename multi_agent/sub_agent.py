"""Sub Executor: search/browse then emit structured report."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from agent_loop.browsecomp_plus_loop import parse_tool_calls
from envs.browsecomp_plus.tools import BrowseCompPlusTools

from .schemas import (
    SubReport,
    parse_sub_report,
    sub_system_prompt,
)
from .search_state import enforce_query_policy


def _looks_like_report(text: str) -> bool:
    t = (text or "").strip()
    if not t or "<tool_call>" in t:
        return False
    if not ("claims" in t or "evidence" in t):
        return False
    # Prefer parseable JSON object
    try:
        start = t.find("{")
        end = t.rfind("}")
        if start < 0 or end <= start:
            return False
        obj = json.loads(t[start : end + 1])
        return isinstance(obj, dict) and (
            bool(obj.get("claims")) or bool(obj.get("evidence"))
        )
    except Exception:
        return "claims" in t


def _format_tool_obs(name: str, content: str) -> str:
    """Pass tool output through; truncation (if any) is done in BrowseCompPlusTools."""
    body = content or ""
    # Preserve newlines for full documents; only flatten ultra-pathological control chars.
    return f"[tool:{name}] {body}"


class SubAgent:
    def __init__(
        self,
        generate_fn: Callable[..., dict[str, Any]],
        tools: BrowseCompPlusTools,
        max_turns: int = 4,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
        report_retries: int = 2,
        multihop: bool = False,
        enforce_query_guards: bool = True,
    ):
        self.generate_fn = generate_fn
        self.tools = tools
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.report_retries = report_retries
        self.multihop = bool(multihop)
        self.enforce_query_guards = bool(enforce_query_guards)

    def _gen_report(self, messages: list[dict[str, Any]]) -> tuple[str, list[int]]:
        """Ask for a clean JSON report; retry if model emits tool calls."""
        final_text = ""
        ids_all: list[int] = []
        for attempt in range(max(1, self.report_retries + 1)):
            gen = self.generate_fn(
                "sub",
                messages,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0 if attempt else min(self.temperature, 0.2),
            )
            text = (gen.get("text") or "").strip()
            ids = list(gen.get("token_ids") or [])
            ids_all.extend(ids)
            messages.append({"role": "assistant", "content": text})
            if _looks_like_report(text) and not parse_tool_calls(text):
                return text, ids_all
            # Reject tool-shaped output and re-prompt.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Invalid. Do NOT call tools. Output ONLY one JSON object:\n"
                        '{"claims":["..."],"evidence":["..."],"sources":["docid",...]}'
                    ),
                }
            )
            final_text = text
        return final_text, ids_all

    def run(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
        tool_budget: int = 3,
        search_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        question = str(context.get("question") or "")
        ss = dict(search_state or context.get("search_state") or {})
        allow_getdoc = "get_document" in self.tools.allowed_tool_names()
        if self.multihop:
            user = (
                f"Goal: {goal}\n"
                f"SearchState: {json.dumps(ss, ensure_ascii=False)}\n"
                f"Context: {json.dumps(context, ensure_ascii=False)}\n"
                f"You may use at most {tool_budget} tool calls.\n"
                "Procedure: constraint queries → extract entities into hypotheses → "
                "entity queries MUST include a hypothesis → JSON report."
            )
            if allow_getdoc:
                user += " Use get_document on promising docids when snippets are incomplete."
        else:
            user = (
                f"Goal: {goal}\n"
                f"Context: {json.dumps(context, ensure_ascii=False)}\n"
                f"You may use at most {tool_budget} tool calls. "
                "Rewrite the Goal into keyword search queries (do not paste the Goal as the query). "
                "Then output a JSON report with short factual claims (no title/date chrome)."
            )
            if allow_getdoc:
                user += " You may call get_document after search."
        system = sub_system_prompt(
            multihop=self.multihop, include_get_document=allow_getdoc
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        tool_calls: list[dict[str, Any]] = []
        n_tools = 0
        final_text = ""
        prompt_ids: list[int] = []
        response_ids: list[int] = []
        response_mask: list[int] = []
        search_spans: list[dict[str, int]] = []

        for _ in range(self.max_turns):
            gen = self.generate_fn(
                "sub",
                messages,
                max_new_tokens=min(256, self.max_new_tokens),
                temperature=self.temperature,
            )
            text = gen.get("text") or ""
            ids = gen.get("token_ids") or []
            if not prompt_ids and gen.get("prompt_ids"):
                prompt_ids = list(gen["prompt_ids"])
            gen_start = len(response_ids)
            response_ids.extend(ids)
            response_mask.extend([1] * len(ids))
            gen_end = len(response_ids)
            messages.append({"role": "assistant", "content": text})
            calls = parse_tool_calls(text)

            # Clean report early → stop
            if _looks_like_report(text) and not calls:
                final_text = text
                break

            if not calls:
                if n_tools == 0:
                    # Keyword-ish fallback from goal (strip instructional prefixes).
                    q = re.sub(
                        r"^(gather evidence to help answer:\s*|find\s+|identify\s+|investigate\s+)",
                        "",
                        goal,
                        flags=re.I,
                    ).strip() or goal
                    calls = [{"name": "search", "arguments": {"query": q[:180]}}]
                else:
                    # Model tried to finish but format bad → force report prompt
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output the JSON report now (no tool calls).",
                        }
                    )
                    final_text, extra_ids = self._gen_report(messages)
                    response_ids.extend(extra_ids)
                    response_mask.extend([1] * len(extra_ids))
                    break

            allowed = self.tools.allowed_tool_names()
            for call in calls:
                if n_tools >= tool_budget:
                    break
                name = call["name"]
                args = call.get("arguments") or {}
                if name not in allowed:
                    # Main-eval: ignore get_document / unknown tools.
                    if name == "get_document" and "get_document" not in allowed:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[tool:get_document] Disabled. Use search only; "
                                    "snippets are already truncated to 512 tokens."
                                ),
                            }
                        )
                    continue
                if name == "search" and self.enforce_query_guards:
                    raw_q = str(args.get("query") or "")
                    new_q, note = enforce_query_policy(
                        raw_q,
                        goal=goal,
                        question=question,
                        search_state=ss,
                    )
                    if new_q and new_q != raw_q:
                        args = {**args, "query": new_q}
                        if note:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"[query_guard:{note}] Rewrote query to: {new_q}"
                                    ),
                                }
                            )
                result = self.tools.call(name, args)
                summary = result.content[:500].replace("\n", " ")
                tc = {
                    "name": name,
                    "args": result.args,
                    "result_summary": summary,
                    "metadata": result.metadata,
                }
                tool_calls.append(tc)
                n_tools += 1
                if name == "search" and gen_end > gen_start:
                    search_spans.append(
                        {
                            "start": int(gen_start),
                            "end": int(gen_end),
                            "step_index": len(search_spans),
                        }
                    )
                tool_toks = list(range(min(32, max(1, len(result.content) // 8))))
                response_ids.extend(tool_toks)
                response_mask.extend([0] * len(tool_toks))
                obs = _format_tool_obs(name, result.content)
                if self.multihop:
                    obs = (
                        obs
                        + "\n\nSearchState: "
                        + json.dumps(
                            {
                                "phase": ss.get("phase", "explore"),
                                "hypotheses": ss.get("hypotheses") or [],
                                "unknown_constraints": (
                                    ss.get("unknown_constraints") or []
                                )[:4],
                            },
                            ensure_ascii=False,
                        )
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": obs,
                    }
                )

            if n_tools >= tool_budget:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Budget exhausted. Output ONLY the JSON report now "
                            "(no <tool_call>)."
                        ),
                    }
                )
                final_text, extra_ids = self._gen_report(messages)
                response_ids.extend(extra_ids)
                response_mask.extend([1] * len(extra_ids))
                break

        if not final_text or not _looks_like_report(final_text):
            messages.append(
                {
                    "role": "user",
                    "content": "Output ONLY the JSON report now (no tool calls).",
                }
            )
            final_text, extra_ids = self._gen_report(messages)
            response_ids.extend(extra_ids)
            response_mask.extend([1] * len(extra_ids))

        report: SubReport = parse_sub_report(final_text)
        # If still empty, synthesize minimal report from tool summaries (keeps Main usable).
        if not report.claims and not report.evidence:
            claims = []
            sources = []
            for tc in tool_calls:
                if tc["name"] == "get_document":
                    claims.append((tc.get("result_summary") or "")[:180])
                    docid = (tc.get("args") or {}).get("docid")
                    if docid:
                        sources.append(str(docid))
                elif tc["name"] == "search":
                    for r in (tc.get("metadata") or {}).get("results") or []:
                        if r.get("snippet"):
                            claims.append(str(r["snippet"])[:180])
                        if r.get("docid"):
                            sources.append(str(r["docid"]))
            report = SubReport(
                claims=[c for c in claims if c][:3] or [f"Investigated: {goal[:120]}"],
                evidence=[c for c in claims if c][:3],
                sources=list(dict.fromkeys(sources))[:8],
            )
        elif not report.sources:
            for tc in tool_calls:
                if tc["name"] == "search":
                    for r in (tc.get("metadata") or {}).get("results") or []:
                        if r.get("docid"):
                            report.sources.append(str(r["docid"]))
                if tc["name"] == "get_document":
                    docid = (tc.get("args") or {}).get("docid")
                    if docid:
                        report.sources.append(str(docid))
            report.sources = list(dict.fromkeys(report.sources))[:8]

        return {
            "report": report.to_dict(),
            "tool_calls": tool_calls,
            "raw_text": final_text,
            "messages": messages,
            "n_search": sum(1 for c in tool_calls if c["name"] == "search"),
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "search_spans": search_spans,
        }
