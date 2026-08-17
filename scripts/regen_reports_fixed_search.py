#!/usr/bin/env python3
"""Regenerate Sub reports from frozen search tool results (adapter swap ablation).

Keeps retrieval evidence from prior episode trajectories unchanged; only re-runs
SubAgent._gen_report under a different Sub LoRA (e.g. query-DPO search → BC report).

Example:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -u scripts/regen_reports_fixed_search.py \\
    --traj-dir trajectories/eval_sub_query_dpo_holdout \\
    --sub-adapter checkpoints/bc_sub_golddoc \\
    --out outputs/reports_qdpo_search_bc_report.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bc.splits import contains_answer  # noqa: E402
from multi_agent.dual_lora import DualLoRAModel  # noqa: E402
from multi_agent.schemas import parse_sub_report, sub_system_prompt  # noqa: E402
from multi_agent.sub_agent import SubAgent, _format_tool_obs  # noqa: E402


def _extract_goal(raw: Any) -> str:
    g = str(raw or "").strip()
    if not g:
        return ""
    if "SPAWN" in g and '"goal"' in g:
        head = g.split("\nuser")[0].strip()
        try:
            obj = json.loads(head)
            jobs = obj.get("jobs") or []
            if jobs and isinstance(jobs[0], dict) and jobs[0].get("goal"):
                return str(jobs[0]["goal"]).strip()
        except Exception:
            pass
        m = re.search(r'"goal"\s*:\s*"((?:\\.|[^"\\])*)"', g)
        if m:
            try:
                return json.loads(f'"{m.group(1)}"')
            except Exception:
                return m.group(1)
    return g


def _search_content(query: str, results: list[dict[str, Any]]) -> str:
    display: list[str] = []
    for i, r in enumerate(results or [], 1):
        snip = r.get("snippet") or r.get("text") or ""
        display.append(f"{i}. docid={r.get('docid')} score={r.get('score')}\n{snip}")
        if r.get("passage"):
            display.append(f"[auto_document] docid={r.get('docid')}\n{r['passage']}")
    if not display:
        return f"No search results found for: {query}"
    return f"Search results for: {query}\n\n" + "\n\n".join(display)


def _getdoc_content(tc: dict[str, Any]) -> str:
    md = tc.get("metadata") or {}
    docid = str((tc.get("args") or {}).get("docid") or md.get("docid") or "")
    text = md.get("text") or md.get("passage") or tc.get("result_summary") or ""
    if md.get("found") is False or (not text and "not found" in str(tc.get("result_summary") or "").lower()):
        return f"Document not found: {docid}"
    return f"Document {docid}:\n{text}"


def _tool_call_assistant(name: str, args: dict[str, Any]) -> dict[str, str]:
    payload = {"name": name, "arguments": args or {}}
    return {
        "role": "assistant",
        "content": f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>",
    }


def _snippets_blob(tool_calls: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for tc in tool_calls or []:
        md = tc.get("metadata") or {}
        for r in md.get("results") or []:
            parts.append(str(r.get("snippet") or ""))
            if r.get("passage"):
                parts.append(str(r.get("passage")))
        if md.get("text") or md.get("passage"):
            parts.append(str(md.get("text") or md.get("passage") or ""))
    return "\n".join(parts)


def _report_to_dict(report: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        return report
    if not report:
        return {"claims": [], "evidence": [], "sources": []}
    text = str(report)
    try:
        return parse_sub_report(text).to_dict()
    except Exception:
        try:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    return obj
        except Exception:
            pass
    return {"claims": [text[:500]], "evidence": [], "sources": []}


def _build_messages(
    *,
    goal: str,
    question: str,
    search_state: dict[str, Any] | None,
    tool_calls: list[dict[str, Any]],
    multihop: bool,
    tool_budget: int,
) -> list[dict[str, Any]]:
    ss = dict(search_state or {})
    context = {"question": question, "search_state": ss}
    if multihop:
        user = (
            f"Goal: {goal}\n"
            f"SearchState: {json.dumps(ss, ensure_ascii=False)}\n"
            f"Context: {json.dumps(context, ensure_ascii=False)}\n"
            f"You may use at most {tool_budget} tool calls.\n"
            "Procedure: constraint queries → extract entities into hypotheses → "
            "entity queries MUST include a hypothesis → JSON report."
        )
    else:
        user = (
            f"Goal: {goal}\n"
            f"Context: {json.dumps(context, ensure_ascii=False)}\n"
            f"You may use at most {tool_budget} tool calls. "
            "Rewrite the Goal into keyword search queries (do not paste the Goal as the query). "
            "Then output a JSON report with short factual claims (no title/date chrome)."
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sub_system_prompt(multihop=multihop, include_get_document=False)},
        {"role": "user", "content": user},
    ]
    for tc in tool_calls or []:
        name = str(tc.get("name") or "search")
        args = dict(tc.get("args") or {})
        messages.append(_tool_call_assistant(name, args))
        if name == "search":
            q = str(args.get("query") or (tc.get("metadata") or {}).get("query") or "")
            content = _search_content(q, list((tc.get("metadata") or {}).get("results") or []))
        elif name == "get_document":
            content = _getdoc_content(tc)
        else:
            content = str(tc.get("result_summary") or "")
        messages.append({"role": "user", "content": _format_tool_obs(name, content)})
    messages.append({"role": "user", "content": "Output the JSON report now (no tool calls)."})
    return messages


def _resolve_model(path: str) -> str:
    p = Path(path)
    if p.exists() and (p / "config.json").exists():
        return str(p)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-dir", type=Path, required=True)
    ap.add_argument("--sub-adapter", type=Path, default=ROOT / "checkpoints/bc_sub_golddoc")
    ap.add_argument("--main-adapter", type=Path, default=ROOT / "checkpoints/bc_main")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics-out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--multihop", action="store_true", default=True)
    ap.add_argument("--no-multihop", action="store_false", dest="multihop")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--report-retries", type=int, default=2)
    ap.add_argument(
        "--shard",
        type=str,
        default="",
        help="Optional k/n shard over trajectory files (0-based k)",
    )
    ap.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=3072,
        help="Left-truncate chat prompt to this many tokens (match BC Sub train ctx)",
    )
    args = ap.parse_args()

    traj_files = sorted(args.traj_dir.glob("*.json"))
    if args.shard:
        k_s, n_s = args.shard.split("/")
        k, nshard = int(k_s), int(n_s)
        traj_files = [p for i, p in enumerate(traj_files) if i % nshard == k]
        print(f"[regen] shard={args.shard} files={len(traj_files)}")
    if args.limit and args.limit > 0:
        traj_files = traj_files[: args.limit]

    done: set[str] = set()
    if args.resume and args.out.exists():
        with args.out.open() as f:
            for line in f:
                if line.strip():
                    done.add(str(json.loads(line).get("query_id")))
        print(f"[regen] resume skip={len(done)}")

    print(f"[regen] load model={args.model} sub={args.sub_adapter}")
    dual = DualLoRAModel(
        model_path=_resolve_model(args.model),
        device=args.device,
        bf16=True,
    )
    # Main adapter unused for report regen, but DualLoRA requires both slots.
    dual.load_adapter("main", args.main_adapter)
    dual.load_adapter("sub", args.sub_adapter)

    import torch

    def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
        """Report-only generate with left-truncated prompt (avoids OOM on long search stacks)."""
        dual.set_adapter(role)
        tmpl_kw: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            dual.tokenizer.apply_chat_template(
                [{"role": "user", "content": "x"}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            tmpl_kw["enable_thinking"] = False
        except TypeError:
            pass
        text = dual.tokenizer.apply_chat_template(messages, **tmpl_kw)
        # Keep the report instruction + recent tool obs (BC Sub was trained short-ctx).
        old_side = getattr(dual.tokenizer, "truncation_side", "right")
        dual.tokenizer.truncation_side = "left"
        enc = dual.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=int(args.max_prompt_tokens),
        )
        dual.tokenizer.truncation_side = old_side
        input_ids = enc["input_ids"].to(dual.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(dual.device)
        with torch.no_grad():
            out = dual.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=0.95,
                pad_token_id=dual.tokenizer.pad_token_id or dual.tokenizer.eos_token_id,
            )
        new_ids = out[0, input_ids.shape[-1] :].tolist()
        gen_text = dual.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": gen_text,
            "token_ids": new_ids,
            "prompt_ids": input_ids[0].tolist(),
            "role": role,
        }

    class _NoTools:
        def allowed_tool_names(self) -> set[str]:
            return set()

    sub = SubAgent(
        generate_fn=generate_fn,
        tools=_NoTools(),  # type: ignore[arg-type]  # only _gen_report used
        max_turns=1,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        report_retries=args.report_retries,
        multihop=bool(args.multihop),
        enforce_query_guards=False,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    n = n_snip = n_rep_old = n_rep_new = 0
    t0 = time.time()
    with args.out.open(mode, encoding="utf-8") as fout:
        for fi, path in enumerate(traj_files):
            ep = json.loads(path.read_text(encoding="utf-8"))
            meta = ep.get("meta") or {}
            qid = str(meta.get("query_id") or ep.get("episode_id") or path.stem)
            if qid in done:
                continue
            question = str(meta.get("question") or "")
            gold = str(meta.get("gold_answer") or meta.get("answer") or "")
            multihop = bool(meta.get("multihop_search", args.multihop))
            ss = meta.get("search_state") if isinstance(meta.get("search_state"), dict) else {}

            reports: list[dict[str, Any]] = []
            per_sub: list[dict[str, Any]] = []
            for step in ep.get("steps") or []:
                if step.get("role") != "sub":
                    continue
                obs = step.get("observation") or {}
                act = step.get("action") or {}
                goal = _extract_goal(obs.get("goal") or act.get("goal") or "")
                ctx = obs.get("context") if isinstance(obs.get("context"), dict) else {}
                if not question:
                    question = str(ctx.get("question") or "")
                step_ss = ctx.get("search_state") if isinstance(ctx.get("search_state"), dict) else ss
                tool_calls = list(step.get("tool_calls") or [])
                old_report = _report_to_dict(step.get("report"))
                snip_blob = _snippets_blob(tool_calls)
                ans_snip = contains_answer(snip_blob, gold) if gold else False
                ans_old = contains_answer(json.dumps(old_report, ensure_ascii=False), gold) if gold else False

                messages = _build_messages(
                    goal=goal or "Investigate the question.",
                    question=question,
                    search_state=step_ss,
                    tool_calls=tool_calls,
                    multihop=multihop,
                    tool_budget=max(1, len(tool_calls)),
                )
                # SubAgent._gen_report mutates messages; copy first.
                msg_copy = [dict(m) for m in messages]
                raw_text, _ = sub._gen_report(msg_copy)
                new_report = _report_to_dict(raw_text)
                ans_new = contains_answer(json.dumps(new_report, ensure_ascii=False), gold) if gold else False

                agent_id = str(step.get("agent_id") or f"sub_{len(reports)}")
                reports.append({"agent_id": agent_id, "goal": goal, "report": new_report})
                per_sub.append(
                    {
                        "agent_id": agent_id,
                        "goal": goal,
                        "n_tool_calls": len(tool_calls),
                        "answer_in_snippets": ans_snip,
                        "answer_in_report_old": ans_old,
                        "answer_in_report_new": ans_new,
                        "report_old": old_report,
                        "report_new": new_report,
                        "report_raw": raw_text[:4000],
                    }
                )
                n_snip += int(ans_snip)
                n_rep_old += int(ans_old)
                n_rep_new += int(ans_new)

            row = {
                "query_id": qid,
                "question": question,
                "gold_answer": gold,
                "reports": reports,
                "n_subs": len(reports),
                "answer_in_snippets": any(x["answer_in_snippets"] for x in per_sub),
                "answer_in_report_old": any(x["answer_in_report_old"] for x in per_sub),
                "answer_in_report_new": any(x["answer_in_report_new"] for x in per_sub),
                "per_sub": per_sub,
                "source_traj": str(path),
                "sub_adapter": str(args.sub_adapter),
                "search_frozen_from": str(args.traj_dir),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if n % 5 == 0 or fi + 1 == len(traj_files):
                print(
                    f"[regen] {n} done ({fi+1}/{len(traj_files)}) "
                    f"snip={n_snip} rep_old={n_rep_old} rep_new={n_rep_new} "
                    f"elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    metrics = {
        "n_episodes": n,
        "frac_answer_in_snippets": n_snip / n if n else 0.0,
        # note: n_snip counts sub-steps above; recompute episode-level below
        "sub_adapter": str(args.sub_adapter),
        "traj_dir": str(args.traj_dir),
        "out": str(args.out),
        "elapsed_sec": time.time() - t0,
    }
    # Episode-level metrics from written file
    ep_snip = ep_old = ep_new = 0
    n_ep = 0
    with args.out.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n_ep += 1
            ep_snip += int(bool(r.get("answer_in_snippets")))
            ep_old += int(bool(r.get("answer_in_report_old")))
            ep_new += int(bool(r.get("answer_in_report_new")))
    metrics.update(
        {
            "n_episodes_file": n_ep,
            "frac_answer_in_snippets": ep_snip / n_ep if n_ep else 0.0,
            "frac_answer_in_report_old": ep_old / n_ep if n_ep else 0.0,
            "frac_answer_in_report_new": ep_new / n_ep if n_ep else 0.0,
            "n_answer_in_report_old": ep_old,
            "n_answer_in_report_new": ep_new,
        }
    )
    mout = args.metrics_out or args.out.with_name(args.out.stem + "_metrics.json")
    mout.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("REGEN_REPORTS_OK")


if __name__ == "__main__":
    main()
