"""Native Main–Sub episode runner with isolated sessions + BM25 bridge."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENAI_API_KEY", "sk-dummy")

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from native_ma import PROMPT_SCHEMA_VERSION, SCHEMA_VERSION
from native_ma.bm25_bridge import BM25Bridge
from native_ma.harness_sessions import make_main_session, make_sub_session
from native_ma.protocol import (
    dumps_user_json,
    looks_like_report,
    main_observation_payload,
    parse_main_action_native,
    parse_sub_report_native,
    parse_sub_search_decision,
    sub_observation_payload,
)
from native_ma.trajectory import RawTrajectoryWriter
from native_ma.versions_util import load_versions_lock
from native_ma.metrics import classify_episode_outcome


def _load_task_by_id(decrypted_jsonl: str | Path, query_id: str) -> dict[str, Any]:
    qid = str(query_id)
    with Path(decrypted_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj.get("query_id")) == qid:
                return {
                    "query_id": qid,
                    "question": obj["query"],
                    "answer": obj["answer"],
                    "evidence_docs": obj.get("evidence_docs"),
                    "gold_docs": obj.get("gold_docs"),
                }
    raise KeyError(f"query_id not found: {qid}")


def _doc_ids(docs: Any) -> set[str]:
    out: set[str] = set()
    if not docs:
        return out
    if isinstance(docs, dict):
        docs = [docs]
    for d in docs:
        if isinstance(d, dict):
            for k in ("docid", "id", "doc_id"):
                if d.get(k) is not None:
                    out.add(str(d[k]))
                    break
        elif isinstance(d, str):
            out.add(d)
    return out


def _answer_in_text(answer: str, text: str) -> bool:
    ans = (answer or "").strip()
    if len(ans) < 3:
        return False
    return ans.lower() in (text or "").lower()


class NativeMARunner:
    def __init__(
        self,
        *,
        index_path: str = "indexes/bm25",
        trajectory_dir: str = "trajectories/native_ma",
        session_root: str = "trajectories/native_ma/sessions",
        max_main_rounds: int = 3,
        sub_max_searches: int = 4,
        k: int = 5,
        snippet_max_tokens: int = 512,
        share_question_with_sub: bool = True,
        prefer_harness: bool = True,
        model: str | None = None,
    ):
        self.bridge = BM25Bridge.from_index(
            index_path, k=k, snippet_max_tokens=snippet_max_tokens
        )
        self.trajectory_dir = Path(trajectory_dir)
        self.session_root = Path(session_root)
        self.max_main_rounds = max_main_rounds
        self.sub_max_searches = sub_max_searches
        self.share_question_with_sub = share_question_with_sub
        self.prefer_harness = prefer_harness
        self.model = model
        self.evaluator = BrowseCompPlusEvaluator(mode="exact_match")
        self.versions = load_versions_lock()

    def run_task(self, task: dict[str, Any], *, split: str = "train") -> dict[str, Any]:
        question = str(task["question"])
        gold_answer = str(task["answer"])
        query_id = str(task.get("query_id") or "")
        gold_ids = _doc_ids(task.get("gold_docs"))
        evidence_ids = _doc_ids(task.get("evidence_docs"))

        episode_id = str(uuid.uuid4())
        writer = RawTrajectoryWriter(
            self.trajectory_dir,
            episode_id=episode_id,
            meta={
                "query_id": query_id,
                "split": split,
                "provider": "minimax",
                "model": self.model or os.environ.get("MINIMAX_MODEL") or "MiniMax-M3",
                "harness_versions": self.versions,
                "prompt_schema_version": PROMPT_SCHEMA_VERSION,
                "schema_version": SCHEMA_VERSION,
                "prefer_harness": self.prefer_harness,
            },
        )
        writer.write_labels(
            {
                "query_id": query_id,
                "split": split,
                "answer": gold_answer,
                "gold_docs": task.get("gold_docs"),
                "evidence_docs": task.get("evidence_docs"),
            }
        )

        main = make_main_session(
            self.session_root / episode_id,
            prefer_harness=self.prefer_harness,
            model=self.model,
        )
        writer.emit(
            "session_created",
            {"role": "main", "session_id": main.session_id, "backend": main.backend},
            role="main",
            session_id=main.session_id,
        )

        reports_for_main: list[dict[str, Any]] = []
        all_hits: list[dict[str, Any]] = []
        n_search = 0
        n_main_rounds = 0
        n_sub_sessions = 0
        final_answer = ""
        token_usage_total: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        t_episode0 = time.time()
        answered_by_main_action = False
        saw_main_answer_action = False
        episode_calls_start = len(self.bridge.calls)

        try:
            for round_id in range(self.max_main_rounds):
                n_main_rounds += 1
                obs = main_observation_payload(
                    question=question,
                    reports=reports_for_main,
                    budget=max(0, self.sub_max_searches),
                    round_id=round_id,
                )
                user = (
                    "BrowseComp-Plus planner observation (JSON).\n"
                    "If SPAWN: give one focused retrieval subgoal.\n"
                    "If ANSWER: give a succinct Exact-Answer-like span only.\n"
                    "Output one JSON action only.\n"
                    + dumps_user_json(obs)
                )
                if not reports_for_main:
                    user += (
                        "\n\nNo Sub reports yet: you MUST SPAWN "
                        "(do not ANSWER from prior knowledge)."
                    )
                writer.emit(
                    "main_input",
                    {"observation": obs},
                    role="main",
                    session_id=main.session_id,
                )
                turn = main.run(user)
                self._accumulate_usage(token_usage_total, turn.usage)
                writer.emit(
                    "main_output",
                    {
                        "text": turn.text,
                        "backend": turn.backend,
                        "latency_s": turn.latency_s,
                        "usage": turn.usage,
                        "error": turn.error,
                    },
                    role="main",
                    session_id=main.session_id,
                )
                action = parse_main_action_native(turn.text)
                # Guard: first turn without reports cannot ANSWER.
                if action.act_type == "ANSWER" and not reports_for_main:
                    from native_ma.protocol import MainActionNative, MainBudget

                    action = MainActionNative(
                        act_type="SPAWN",
                        subgoal=(
                            action.answer[:200]
                            if action.answer
                            else f"Gather evidence for: {question[:180]}"
                        ),
                        search_scope="corpus search",
                        expected_return="supported facts with docids",
                        budget=MainBudget(max_search_calls=self.sub_max_searches),
                    )
                    writer.emit(
                        "main_guard_force_spawn",
                        action.to_dict(),
                        role="main",
                        session_id=main.session_id,
                    )
                writer.emit(
                    "main_decision",
                    action.to_dict(),
                    role="main",
                    session_id=main.session_id,
                )

                if action.act_type == "ANSWER":
                    final_answer = action.answer
                    answered_by_main_action = True
                    saw_main_answer_action = True
                    break

                # Last planner round with reports already in hand: prefer ANSWER
                # over another SPAWN so episodes close with a Main decision.
                if (
                    round_id >= self.max_main_rounds - 1
                    and reports_for_main
                    and action.act_type == "SPAWN"
                ):
                    from native_ma.protocol import MainActionNative, MainBudget

                    last = reports_for_main[-1].get("report") or {}
                    guess = str(
                        last.get("answer_or_finding")
                        or (last.get("claims") or [""])[0]
                        or ""
                    ).strip()
                    # Ask Main once more explicitly to ANSWER.
                    force_user = (
                        "Budget exhausted. You MUST ANSWER now using Sub reports only. "
                        "Output {\"act_type\":\"ANSWER\",\"answer\":\"<succinct Exact Answer span>\"}. "
                        "Prefer a concrete name/title/number from claims/evidence; "
                        "avoid long explanations.\n"
                        + dumps_user_json(
                            main_observation_payload(
                                question=question,
                                reports=reports_for_main,
                                budget=0,
                                round_id=round_id,
                            )
                        )
                    )
                    writer.emit(
                        "main_input",
                        {"observation": {"force_answer": True}, "step": "final"},
                        role="main",
                        session_id=main.session_id,
                    )
                    force_turn = main.run(force_user)
                    self._accumulate_usage(token_usage_total, force_turn.usage)
                    writer.emit(
                        "main_output",
                        {
                            "text": force_turn.text,
                            "backend": force_turn.backend,
                            "latency_s": force_turn.latency_s,
                            "usage": force_turn.usage,
                            "error": force_turn.error,
                            "step": "final_force_answer",
                        },
                        role="main",
                        session_id=main.session_id,
                    )
                    force_act = parse_main_action_native(force_turn.text)
                    if force_act.act_type != "ANSWER" or not force_act.answer.strip():
                        force_act = MainActionNative(
                            act_type="ANSWER",
                            answer=guess or "unknown",
                            budget=MainBudget(max_search_calls=0),
                        )
                    writer.emit(
                        "main_decision",
                        {**force_act.to_dict(), "forced_final_answer": True},
                        role="main",
                        session_id=main.session_id,
                    )
                    final_answer = force_act.answer
                    answered_by_main_action = True
                    saw_main_answer_action = True
                    break

                n_sub_sessions += 1
                sub_budget = int(action.budget.max_search_calls or self.sub_max_searches)
                sub_budget = max(1, min(sub_budget, self.sub_max_searches))
                sub = make_sub_session(
                    self.session_root / episode_id,
                    prefer_harness=self.prefer_harness,
                    model=self.model,
                )
                writer.emit(
                    "session_created",
                    {
                        "role": "sub",
                        "session_id": sub.session_id,
                        "backend": sub.backend,
                        "subgoal": action.subgoal,
                    },
                    role="sub",
                    session_id=sub.session_id,
                )

                report, n_search_delta, hits = self._run_sub(
                    sub=sub,
                    writer=writer,
                    subgoal=action.subgoal,
                    question=question,
                    sub_budget=sub_budget,
                    token_usage_total=token_usage_total,
                )
                n_search += n_search_delta
                all_hits.extend(hits)
                sub.close()

                if report is None:
                    from native_ma.protocol import SubReportNative

                    report = SubReportNative(
                        subgoal=action.subgoal,
                        status="FAILED",
                        remaining_uncertainty="no report produced",
                    )

                report_event_payload = {
                    "report": report.to_dict(),
                    "legacy": report.to_legacy_dict(),
                    "from_sub_session": sub.session_id,
                    "subgoal": action.subgoal,
                }
                reports_for_main.append(report_event_payload)
                writer.emit(
                    "main_received_report",
                    report_event_payload,
                    role="main",
                    session_id=main.session_id,
                )
            else:
                if reports_for_main and not saw_main_answer_action:
                    last = reports_for_main[-1]["report"]
                    final_answer = str(
                        last.get("answer_or_finding")
                        or (last.get("claims") or [""])[0]
                    )
        finally:
            main.close()

        resp_for_eval = f"Exact Answer: {final_answer}"
        ev = self.evaluator.evaluate(question, resp_for_eval, gold_answer)
        # Empty answers must never count as EM ("" is a substring of any gold).
        is_correct = bool(ev.is_correct) and bool(str(final_answer or "").strip())
        retrieved_ids = {str(h.get("docid")) for h in all_hits if h.get("docid")}
        snippet_blob = "\n".join(str(h.get("snippet") or "") for h in all_hits)
        report_blob = json.dumps(reports_for_main, ensure_ascii=False)
        gold_hit = 1.0 if (gold_ids and (gold_ids & retrieved_ids)) else 0.0
        evidence_hit = (
            1.0 if (evidence_ids and (evidence_ids & retrieved_ids)) else 0.0
        )
        abd_hit = 1.0 if _answer_in_text(gold_answer, snippet_blob) else 0.0
        answer_visible = 1.0 if _answer_in_text(gold_answer, snippet_blob) else 0.0
        report_retention = 1.0 if _answer_in_text(gold_answer, report_blob) else 0.0
        next_hop_evidence_hit = 0.0
        ep_calls = self.bridge.calls[episode_calls_start:]
        if evidence_ids and len(ep_calls) >= 2:
            later_ids: set[str] = set()
            for call in ep_calls[1:]:
                later_ids |= {str(h.get("docid")) for h in call.hits if h.get("docid")}
            next_hop_evidence_hit = 1.0 if (evidence_ids & later_ids) else 0.0

        failure_type, quality_flags = classify_episode_outcome(
            final_answer=final_answer,
            answered_by_main_action=answered_by_main_action,
            n_search=n_search,
            reports=reports_for_main,
            is_correct=is_correct,
            n_sub_sessions=n_sub_sessions,
        )

        metrics = {
            "final_em": 1.0 if is_correct else 0.0,
            "gold_doc_hit@k": gold_hit,
            "evidence_doc_hit@k": evidence_hit,
            "abd_hit@k": abd_hit,
            "answer_visible@512": answer_visible,
            "next_hop_evidence_hit": next_hop_evidence_hit,
            "report_evidence_retention": report_retention,
            "n_search": n_search,
            "n_main_rounds": n_main_rounds,
            "n_sub_sessions": n_sub_sessions,
            "n_unique_docids": len(retrieved_ids),
            "token_usage": token_usage_total,
            "wall_time_s": time.time() - t_episode0,
            "failure_type": failure_type,
            "quality_flags": quality_flags,
            "answered_by_main_action": answered_by_main_action,
            "final_answer": final_answer,
            "extracted_answer": ev.extracted_answer,
            "evaluator_raw_is_correct": bool(ev.is_correct),
        }
        writer.emit("episode_metrics", metrics)
        writer.emit(
            "episode_end",
            {"final_answer": final_answer, "is_correct": is_correct},
        )

        summary = {
            "episode_id": episode_id,
            "query_id": query_id,
            "split": split,
            "raw_path": str(writer.path),
            "labels_path": str(writer.labels_path),
            "main_session_id": main.session_id,
            "metrics": metrics,
            "reports": reports_for_main,
        }
        summary_path = self.trajectory_dir / f"{episode_id}.summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    def _run_sub(
        self,
        *,
        sub,
        writer: RawTrajectoryWriter,
        subgoal: str,
        question: str,
        sub_budget: int,
        token_usage_total: dict[str, int],
    ):
        search_history: list[dict[str, Any]] = []
        hits_all: list[dict[str, Any]] = []
        n_search = 0
        report = None
        max_steps = sub_budget * 2 + 2

        for step in range(max_steps):
            remaining = max(0, sub_budget - n_search)
            sub_obs = sub_observation_payload(
                subgoal=subgoal,
                question=question,
                tool_budget=remaining,
                search_history=search_history,
                share_question=self.share_question_with_sub,
            )
            prompt = (
                "BrowseComp-Plus Sub observation (JSON).\n"
                "Use short keyword queries; extract short claims + docids from snippets.\n"
                "Emit SEARCH decision or REPORT JSON "
                "(REPORT must include non-empty claims/evidence when possible).\n"
                if step == 0
                else "Continue deep research. Prefer a new short keyword query if prior hits were weak.\n"
                "Emit next SEARCH decision or final REPORT JSON.\n"
            ) + dumps_user_json(sub_obs)
            writer.emit(
                "sub_input",
                {"observation": sub_obs, "step": step},
                role="sub",
                session_id=sub.session_id,
            )
            sub_turn = sub.run(prompt)
            self._accumulate_usage(token_usage_total, sub_turn.usage)
            writer.emit(
                "sub_output",
                {
                    "text": sub_turn.text,
                    "backend": sub_turn.backend,
                    "latency_s": sub_turn.latency_s,
                    "usage": sub_turn.usage,
                    "error": sub_turn.error,
                    "step": step,
                },
                role="sub",
                session_id=sub.session_id,
            )

            decision = parse_sub_search_decision(sub_turn.text)
            wants_search = (
                decision is not None
                and decision.next_action == "SEARCH"
                and bool(decision.query)
            )

            if looks_like_report(sub_turn.text) and not wants_search:
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=sub_turn.text,
                    subgoal=subgoal,
                    assess_dec=decision,
                    search_history=search_history,
                    step=f"{step}.early_report",
                )
                break

            if decision is None:
                if looks_like_report(sub_turn.text):
                    report = self._finalize_sub_report(
                        sub=sub,
                        writer=writer,
                        token_usage_total=token_usage_total,
                        text=sub_turn.text,
                        subgoal=subgoal,
                        assess_dec=None,
                        search_history=search_history,
                        step=f"{step}.early_report",
                    )
                    break
                writer.emit(
                    "sub_parse_error",
                    {"text": (sub_turn.text or "")[:1000]},
                    role="sub",
                    session_id=sub.session_id,
                )
                break

            writer.emit(
                "sub_search_decision",
                decision.to_dict(),
                role="sub",
                session_id=sub.session_id,
            )

            if decision.next_action == "REPORT" or not decision.query:
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=sub_turn.text,
                    subgoal=subgoal,
                    assess_dec=decision,
                    search_history=search_history,
                    step=f"{step}.early_report",
                )
                break

            if remaining <= 0:
                report = parse_sub_report_native(
                    sub_turn.text, default_subgoal=subgoal
                )
                report.status = "FAILED"
                report.remaining_uncertainty = "tool budget exhausted"
                writer.emit(
                    "sub_report",
                    report.to_dict(),
                    role="sub",
                    session_id=sub.session_id,
                )
                break

            record = self.bridge.search(decision.query)
            n_search += 1
            hits_all.extend(record.hits)
            tool_payload = self.bridge.model_visible_tool_result(record)
            writer.emit(
                "tool_call",
                {
                    "name": "search",
                    "arguments": {"query": decision.query},
                    "call_id": record.call_id,
                    "identity_ok": record.identity_ok,
                },
                role="sub",
                session_id=sub.session_id,
            )
            writer.emit(
                "tool_result",
                tool_payload,
                role="sub",
                session_id=sub.session_id,
            )
            search_history.append(
                {
                    "query": decision.query,
                    "n_hits": len(record.hits),
                    "top_docids": [h.get("docid") for h in record.hits[:3]],
                }
            )
            tool_msg = (
                "Tool result for your last SEARCH (JSON).\n"
                "Extract any usable short facts and docids from snippets.\n"
                "You MUST reply with one JSON object that includes "
                "result_assessment={useful,new_facts,remaining_gap} and "
                "next_action=SEARCH|REPORT. If SEARCH, use a NEW short keyword query.\n"
                "If REPORT, fill answer_or_finding + claims + evidence quotes + sources.\n"
                + dumps_user_json(tool_payload)
            )
            writer.emit(
                "sub_tool_feedback",
                {"tool_payload": tool_payload},
                role="sub",
                session_id=sub.session_id,
            )
            assess_turn = sub.run(tool_msg)
            self._accumulate_usage(token_usage_total, assess_turn.usage)
            writer.emit(
                "sub_output",
                {
                    "text": assess_turn.text,
                    "backend": assess_turn.backend,
                    "latency_s": assess_turn.latency_s,
                    "usage": assess_turn.usage,
                    "error": assess_turn.error,
                    "step": f"{step}.assess",
                },
                role="sub",
                session_id=sub.session_id,
            )

            assess_text, assess_dec, assess_retried = self._ensure_post_tool_assessment(
                sub=sub,
                writer=writer,
                token_usage_total=token_usage_total,
                text=assess_turn.text,
                step=step,
            )
            assess_wants_search = (
                assess_dec is not None
                and assess_dec.next_action == "SEARCH"
                and bool(assess_dec.query)
            )
            if assess_dec is not None:
                payload = assess_dec.to_dict()
                if assess_retried:
                    payload["assessment_retry"] = True
                writer.emit(
                    "sub_search_decision",
                    payload,
                    role="sub",
                    session_id=sub.session_id,
                )
            if looks_like_report(assess_text) and not assess_wants_search:
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=assess_text,
                    subgoal=subgoal,
                    assess_dec=assess_dec,
                    search_history=search_history,
                    step=f"{step}.report",
                )
                break
            if assess_dec is not None and (
                assess_dec.next_action == "REPORT" or not assess_dec.query
            ):
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=assess_text,
                    subgoal=subgoal,
                    assess_dec=assess_dec,
                    search_history=search_history,
                    step=f"{step}.report",
                )
                break
            # else continue loop; next sub_input will include updated search_history

        return report, n_search, hits_all

    @staticmethod
    def _report_is_weak(report) -> bool:
        return not (
            (report.claims and any(str(c).strip() for c in report.claims))
            or str(report.answer_or_finding or "").strip()
            or (report.evidence and any(getattr(e, "quote_or_snippet", "") for e in report.evidence))
        )

    def _finalize_sub_report(
        self,
        *,
        sub,
        writer: RawTrajectoryWriter,
        token_usage_total: dict[str, int],
        text: str,
        subgoal: str,
        assess_dec,
        search_history: list[dict[str, Any]],
        step: str,
    ):
        """Ensure REPORT has concrete claims/finding; retry once if empty."""
        from native_ma.protocol import EvidenceItem, SubReportNative

        report = parse_sub_report_native(text, default_subgoal=subgoal)
        if not self._report_is_weak(report):
            writer.emit(
                "sub_report",
                report.to_dict(),
                role="sub",
                session_id=sub.session_id,
            )
            return report

        retry_msg = (
            "Invalid REPORT: claims/answer_or_finding/evidence are empty.\n"
            "Output ONE full REPORT JSON now with:\n"
            "- answer_or_finding: succinct Exact-Answer-like span or best candidate\n"
            "- claims: 1-3 short factual findings from snippets\n"
            "- evidence: quotes with doc_id from tool hits\n"
            "- sources: docids\n"
            "- status: SUPPORTED|PARTIAL|FAILED\n"
            f"Subgoal: {subgoal}\n"
            f"Recent search history: {json.dumps(search_history[-3:], ensure_ascii=False)}"
        )
        writer.emit(
            "sub_report_retry",
            {"reason": "empty_report_fields"},
            role="sub",
            session_id=sub.session_id,
        )
        retry_turn = sub.run(retry_msg)
        self._accumulate_usage(token_usage_total, retry_turn.usage)
        writer.emit(
            "sub_output",
            {
                "text": retry_turn.text,
                "backend": retry_turn.backend,
                "latency_s": retry_turn.latency_s,
                "usage": retry_turn.usage,
                "error": retry_turn.error,
                "step": f"{step}_retry",
            },
            role="sub",
            session_id=sub.session_id,
        )
        report = parse_sub_report_native(retry_turn.text, default_subgoal=subgoal)

        if self._report_is_weak(report):
            # Last resort: lift facts from assessment / history so Main is not empty-handed.
            facts = []
            if assess_dec is not None:
                facts.extend([str(x) for x in (assess_dec.known_facts or []) if str(x).strip()])
                ra = assess_dec.result_assessment
                if ra is not None:
                    facts.extend([str(x) for x in (ra.new_facts or []) if str(x).strip()])
            facts = [f for f in facts if f][:3]
            docids = []
            for h in search_history:
                for d in h.get("top_docids") or []:
                    if d and str(d) not in docids:
                        docids.append(str(d))
            report = SubReportNative(
                subgoal=subgoal,
                status="PARTIAL" if facts else "FAILED",
                answer_or_finding=facts[0] if facts else "",
                claims=facts,
                sources=docids[:5],
                evidence=[
                    EvidenceItem(doc_id=d, quote_or_snippet="", source_rank=i)
                    for i, d in enumerate(docids[:3])
                ],
                remaining_uncertainty="model omitted filled report; synthesized from assessments",
                suggested_next_hop="",
            )
            writer.emit(
                "sub_report_synthesized",
                {"from_assessment_facts": True},
                role="sub",
                session_id=sub.session_id,
            )

        writer.emit(
            "sub_report",
            {**report.to_dict(), "report_retry": True},
            role="sub",
            session_id=sub.session_id,
        )
        return report

    def _ensure_post_tool_assessment(
        self,
        *,
        sub,
        writer: RawTrajectoryWriter,
        token_usage_total: dict[str, int],
        text: str,
        step: int,
    ):
        """One retry if post-tool JSON omits result_assessment."""
        from native_ma.protocol import ResultAssessment

        dec = parse_sub_search_decision(text)
        if dec is not None and dec.result_assessment is not None:
            return text, dec, False
        # Direct REPORT without assessment → force assessment decision first.
        retry_msg = (
            "Invalid after tool result: you omitted result_assessment.\n"
            "Resend ONE JSON object with ALL of:\n"
            'known_facts, information_gap, search_intent, '
            'result_assessment={useful,new_facts,remaining_gap}, '
            "next_action=SEARCH|REPORT"
            " (and query if SEARCH). Do not output a bare REPORT yet."
        )
        writer.emit(
            "sub_assessment_retry",
            {"reason": "missing_result_assessment"},
            role="sub",
            session_id=sub.session_id,
        )
        retry_turn = sub.run(retry_msg)
        self._accumulate_usage(token_usage_total, retry_turn.usage)
        writer.emit(
            "sub_output",
            {
                "text": retry_turn.text,
                "backend": retry_turn.backend,
                "latency_s": retry_turn.latency_s,
                "usage": retry_turn.usage,
                "error": retry_turn.error,
                "step": f"{step}.assess_retry",
            },
            role="sub",
            session_id=sub.session_id,
        )
        dec2 = parse_sub_search_decision(retry_turn.text)
        if dec2 is not None and dec2.result_assessment is None:
            # Last resort: attach an explicit empty assessment marker so the
            # trajectory records the requirement was enforced structurally.
            dec2.result_assessment = ResultAssessment(
                useful=False,
                new_facts=[],
                remaining_gap="model_omitted_assessment",
            )
        return retry_turn.text, dec2, True

    @staticmethod
    def _accumulate_usage(total: dict[str, int], usage: dict[str, Any]) -> None:
        if not usage:
            return
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if k in usage:
                total[k] = int(total.get(k, 0)) + int(usage.get(k) or 0)


def run_query_id(
    query_id: str,
    *,
    decrypted_jsonl: str = "data/browsecomp_plus_decrypted.jsonl",
    split: str = "train",
    **kwargs: Any,
) -> dict[str, Any]:
    task = _load_task_by_id(decrypted_jsonl, query_id)
    runner = NativeMARunner(**kwargs)
    return runner.run_task(task, split=split)
