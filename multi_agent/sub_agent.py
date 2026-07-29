"""Sub Executor: search/browse then emit structured report."""

from __future__ import annotations

import json
from typing import Any, Callable

from agent_loop.browsecomp_plus_loop import parse_tool_calls
from envs.browsecomp_plus.tools import BrowseCompPlusTools

from .schemas import SUB_SYSTEM_PROMPT, SubReport, parse_sub_report


class SubAgent:
    def __init__(
        self,
        generate_fn: Callable[..., dict[str, Any]],
        tools: BrowseCompPlusTools,
        max_turns: int = 4,
        max_new_tokens: int = 256,
        temperature: float = 0.3,
    ):
        self.generate_fn = generate_fn
        self.tools = tools
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def run(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
        tool_budget: int = 3,
    ) -> dict[str, Any]:
        context = context or {}
        user = (
            f"Goal: {goal}\n"
            f"Context: {json.dumps(context, ensure_ascii=False)}\n"
            f"You may use at most {tool_budget} tool calls. "
            "Search/browse as needed, then output the JSON report."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SUB_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        tool_calls: list[dict[str, Any]] = []
        n_tools = 0
        final_text = ""
        prompt_ids: list[int] = []
        response_ids: list[int] = []
        response_mask: list[int] = []

        for _ in range(self.max_turns):
            gen = self.generate_fn(
                "sub",
                messages,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            text = gen.get("text") or ""
            ids = gen.get("token_ids") or []
            if not prompt_ids and gen.get("prompt_ids"):
                prompt_ids = list(gen["prompt_ids"])
            response_ids.extend(ids)
            response_mask.extend([1] * len(ids))
            messages.append({"role": "assistant", "content": text})
            calls = parse_tool_calls(text)

            # If model already produced a report JSON, stop
            if not calls and ("claims" in text or "evidence" in text):
                final_text = text
                break

            if not calls:
                # force one search on first empty turn
                if n_tools == 0:
                    calls = [{"name": "search", "arguments": {"query": goal[:180]}}]
                else:
                    final_text = text
                    break

            for call in calls:
                if n_tools >= tool_budget:
                    break
                name = call["name"]
                args = call.get("arguments") or {}
                if name not in {"search", "get_document"}:
                    continue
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
                # mask tool observation tokens (approximate)
                tool_toks = list(range(min(32, max(1, len(result.content) // 8))))
                response_ids.extend(tool_toks)
                response_mask.extend([0] * len(tool_toks))
                messages.append(
                    {
                        "role": "user",
                        "content": f"[tool:{name}] {result.content[:3000]}",
                    }
                )

            if n_tools >= tool_budget:
                # ask for report
                messages.append(
                    {
                        "role": "user",
                        "content": "Budget exhausted. Output the JSON report now.",
                    }
                )
                gen = self.generate_fn(
                    "sub",
                    messages,
                    max_new_tokens=self.max_new_tokens,
                    temperature=0.1,
                )
                final_text = gen.get("text") or ""
                ids = gen.get("token_ids") or []
                response_ids.extend(ids)
                response_mask.extend([1] * len(ids))
                messages.append({"role": "assistant", "content": final_text})
                break

        if not final_text:
            messages.append(
                {"role": "user", "content": "Output the JSON report now."}
            )
            gen = self.generate_fn(
                "sub",
                messages,
                max_new_tokens=self.max_new_tokens,
                temperature=0.1,
            )
            final_text = gen.get("text") or ""
            ids = gen.get("token_ids") or []
            response_ids.extend(ids)
            response_mask.extend([1] * len(ids))

        report: SubReport = parse_sub_report(final_text)
        # ensure sources include retrieved docids if missing
        if not report.sources:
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
        }
