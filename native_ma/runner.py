"""Native Main–Sub episode runner (Harness spawn + BM25 bridge)."""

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
from native_ma.harness_sessions import DEFAULT_CORDIS, make_main_session, make_sub_session
from native_ma.harness_runtime import HarnessEpisodeRuntime
from multi_agent.search_state import (
    empty_search_state,
    enforce_query_policy,
    merge_search_state,
)
from native_ma.progress import Progress
from native_ma.protocol import (
    EvidenceItem,
    MainActionNative,
    MainBudget,
    ResultAssessment,
    SubReportNative,
    SubSearchDecision,
    best_span_from_reports,
    dumps_user_json,
    is_good_main_answer_span,
    looks_like_reasoning_leak,
    looks_like_json_subgoal,
    looks_like_invalid_main_answer,
    looks_like_uncertainty_prose,
    MAX_MAIN_ANSWER_CHARS,
    extract_subgoal_from_json_blob,
    fallback_main_subgoal,
    main_observation_report_entry,
    report_is_usable_for_main,
    report_is_grounded_for_main,
    sanitize_report_against_snippets,
    looks_like_report,
    main_observation_payload,
    parse_main_action_native,
    parse_sub_report_native,
    parse_sub_search_decision,
    strip_think_blocks,
    reports_have_substantive_conclusion,
    report_has_substantive_conclusion,
    SUB_REPORT_TOOL_TAIL,
    SUB_USER_HINT,
    SUB_HARNESS_TASK_TAIL,
    build_submit_report_retry_prompt,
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


def _short_console(text: str, n: int = 160) -> str:
    s = " ".join((text or "").split())
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


def _obs_search_state(
    state: dict[str, Any] | None,
    *,
    with_constraints: bool = True,
) -> dict[str, Any]:
    """Compact search_state slice for model-visible observations."""
    state = state or {}
    out: dict[str, Any] = {
        "phase": state.get("phase"),
        "hypotheses": list(state.get("hypotheses") or [])[:5],
    }
    if with_constraints:
        out["unknown_constraints"] = list(state.get("unknown_constraints") or [])[:4]
    return out


class NativeMARunner:
    def __init__(
        self,
        *,
        index_path: str = "indexes/bm25",
        trajectory_dir: str = "trajectories/native_ma",
        session_root: str = "trajectories/native_ma/sessions",
        max_main_rounds: int = 3,
        sub_max_searches: int = 5,
        k: int = 5,
        snippet_max_tokens: int = 512,
        share_question_with_sub: bool = False,
        main_reset_harness_each_round: bool = True,
        prefer_harness: bool = True,
        allow_direct_fallback: bool = True,
        cordis_path: str | Path | None = None,
        model: str | None = None,
        verbose: bool = True,
    ):
        self.bridge = BM25Bridge.from_index(
            index_path, k=k, snippet_max_tokens=snippet_max_tokens
        )
        self.index_path = index_path
        self.bm25_k = k
        self.bm25_snippet_max_tokens = snippet_max_tokens
        self.trajectory_dir = Path(trajectory_dir)
        self.session_root = Path(session_root)
        self.max_main_rounds = max_main_rounds
        self.sub_max_searches = sub_max_searches
        self.share_question_with_sub = share_question_with_sub
        self.main_reset_harness_each_round = main_reset_harness_each_round
        self.prefer_harness = prefer_harness
        self.allow_direct_fallback = allow_direct_fallback
        self.cordis_path = Path(cordis_path) if cordis_path else None
        self.model = model
        self.verbose = verbose
        self.progress = Progress(enabled=verbose)
        self.evaluator = BrowseCompPlusEvaluator(mode="exact_match")
        self.versions = load_versions_lock()

    def run_task(self, task: dict[str, Any], *, split: str = "train") -> dict[str, Any]:
        question = str(task["question"])
        gold_answer = str(task["answer"])
        query_id = str(task.get("query_id") or "")
        gold_ids = _doc_ids(task.get("gold_docs"))
        evidence_ids = _doc_ids(task.get("evidence_docs"))

        episode_id = str(uuid.uuid4())
        spawn_cordis = self.cordis_path or DEFAULT_CORDIS
        harness_mode = "spawn_b" if self.prefer_harness else "direct"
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
                "allow_direct_fallback": self.allow_direct_fallback,
                "harness_mode": harness_mode,
                "main_reset_harness_each_round": self.main_reset_harness_each_round,
                "share_question_with_sub": self.share_question_with_sub,
                "cordis_path": str(spawn_cordis) if self.prefer_harness else None,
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

        harness_rt: HarnessEpisodeRuntime | None = None
        if self.prefer_harness:
            harness_rt = HarnessEpisodeRuntime(
                self.session_root / episode_id,
                model=self.model,
                allow_direct_fallback=self.allow_direct_fallback,
                cordis_path=spawn_cordis,
                progress=self.progress,
                index_path=self.index_path,
                bm25_k=self.bm25_k,
                bm25_snippet_max_tokens=self.bm25_snippet_max_tokens,
                bm25_bridge=self.bridge,
            )
            main = harness_rt.create_main_session()
        else:
            # Debug/ablation only: MiniMax-direct, no Harness subprocess.
            main = make_main_session(
                self.session_root / episode_id,
                prefer_harness=False,
                allow_direct_fallback=True,
                model=self.model,
                harness_mode="direct",
                progress=self.progress,
            )
        self.progress.section(f"episode qid={query_id} mode={harness_mode}")
        self.progress.main(f"session={main.session_id} backend={main.backend}")
        writer.emit(
            "session_created",
            {
                "role": "main",
                "session_id": main.session_id,
                "backend": main.backend,
                "harness_mode": main.harness_mode,
                "parent_session_id": main.parent_session_id,
            },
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
        episode_calls_start = len(self.bridge.calls)
        search_state = empty_search_state(question)

        try:
            for round_id in range(self.max_main_rounds):
                n_main_rounds += 1
                obs = main_observation_payload(
                    question=question,
                    reports=reports_for_main,
                    budget=max(0, self.sub_max_searches),
                    round_id=round_id,
                )
                obs["search_state"] = _obs_search_state(search_state)
                user = (
                    "BrowseComp-Plus planner observation (JSON).\n"
                    "Reason over Sub reports like Explanation; if ANSWER, emit only a "
                    "succinct Exact Answer span supported by those reports.\n"
                    "Follow the few-shot: SPAWN one focused subgoal per turn; "
                    "ANSWER by copying a short span from Sub claims/evidence quotes.\n"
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
                self.progress.main(
                    f"round={round_id} waiting model "
                    f"(reports={len(reports_for_main)}, "
                    f"history={len(obs.get('history_summary') or [])}) …"
                )
                turn = main.run(user)
                self._accumulate_usage(token_usage_total, turn.usage)
                self.progress.main(
                    f"round={round_id} got reply backend={turn.backend} "
                    f"latency={turn.latency_s:.1f}s "
                    f"text={_short_console(turn.text)}"
                )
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
                    fallback_sg = strip_think_blocks(action.answer)[:200]
                    if looks_like_invalid_main_answer(fallback_sg):
                        fallback_sg = fallback_main_subgoal(
                            question, search_state, raw_text=turn.text
                        )
                    action = MainActionNative(
                        act_type="SPAWN",
                        subgoal=fallback_sg,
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
                # Guard: SPAWN subgoal must not be raw think / JSON blob / empty.
                if action.act_type == "SPAWN" and (
                    not (action.subgoal or "").strip()
                    or looks_like_reasoning_leak(action.subgoal)
                    or looks_like_json_subgoal(action.subgoal)
                ):
                    cleaned = extract_subgoal_from_json_blob(action.subgoal) or extract_subgoal_from_json_blob(
                        turn.text
                    )
                    action = MainActionNative(
                        act_type="SPAWN",
                        subgoal=(
                            cleaned
                            if cleaned
                            else fallback_main_subgoal(
                                question, search_state, raw_text=turn.text
                            )
                        ),
                        search_scope=action.search_scope or "corpus search",
                        expected_return=action.expected_return
                        or "candidate entities + evidence",
                        budget=action.budget,
                    )
                    writer.emit(
                        "main_guard_clean_subgoal",
                        {**action.to_dict(), "reason": "reasoning_or_json_subgoal"},
                        role="main",
                        session_id=main.session_id,
                    )
                # Guard: ANSWER must be a short span, not Sub JSON / reasoning.
                if action.act_type == "ANSWER" and looks_like_invalid_main_answer(
                    action.answer
                ):
                    repaired = best_span_from_reports(reports_for_main)
                    if (
                        round_id >= self.max_main_rounds - 1
                        and reports_for_main
                        and not is_good_main_answer_span(repaired)
                    ):
                        final_answer = self._force_main_answer(
                            main=main,
                            writer=writer,
                            token_usage_total=token_usage_total,
                            question=question,
                            reports_for_main=reports_for_main,
                            round_id=round_id,
                            search_state=search_state,
                        )
                        answered_by_main_action = True
                        break
                    writer.emit(
                        "main_guard_clean_answer",
                        {
                            "original": (action.answer or "")[:300],
                            "repaired": repaired,
                            "reason": "json_or_sub_protocol_answer",
                        },
                        role="main",
                        session_id=main.session_id,
                    )
                    action = MainActionNative(
                        act_type="ANSWER",
                        answer=repaired if is_good_main_answer_span(repaired) else "",
                        budget=MainBudget(max_search_calls=0),
                    )
                # Guard: ANSWER requires at least one Sub report with finding/claims.
                if (
                    action.act_type == "ANSWER"
                    and reports_for_main
                    and not reports_have_substantive_conclusion(reports_for_main)
                ):
                    if round_id < self.max_main_rounds - 1:
                        action = MainActionNative(
                            act_type="SPAWN",
                            subgoal=fallback_main_subgoal(
                                question, search_state, raw_text=turn.text
                            ),
                            search_scope="corpus search",
                            expected_return=(
                                "answer_or_finding + claims with docids from snippets"
                            ),
                            budget=MainBudget(max_search_calls=self.sub_max_searches),
                        )
                        writer.emit(
                            "main_guard_force_spawn",
                            {
                                **action.to_dict(),
                                "reason": "answer_without_substantive_report",
                            },
                            role="main",
                            session_id=main.session_id,
                        )
                    else:
                        writer.emit(
                            "main_guard_weak_reports",
                            {
                                "reason": "answer_without_substantive_report",
                                "last_round": True,
                            },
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
                    self.progress.main(f"ANSWER → {_short_console(action.answer, 80)}")
                else:
                    self.progress.main(
                        f"SPAWN subgoal={_short_console(action.subgoal, 100)}"
                    )

                if action.act_type == "ANSWER":
                    final_answer = self._clean_final_answer(
                        action.answer, reports_for_main
                    )
                    answered_by_main_action = True
                    break

                # Still run SPAWN on the last planner round so the second hop
                # can execute; force ANSWER only after that Sub returns.
                n_sub_sessions += 1
                sub_budget = int(action.budget.max_search_calls or self.sub_max_searches)
                sub_budget = max(1, min(sub_budget, self.sub_max_searches))
                if harness_rt is not None:
                    sub = harness_rt.spawn_sub_session(
                        parent_session_id=main.session_id,
                        subgoal=action.subgoal,
                    )
                else:
                    sub = make_sub_session(
                        self.session_root / episode_id,
                        prefer_harness=False,
                        allow_direct_fallback=True,
                        model=self.model,
                        harness_mode="direct",
                        parent_session_id=main.session_id,
                        progress=self.progress,
                    )
                self.progress.sub(
                    f"spawned session={sub.session_id} budget={sub_budget}"
                )
                writer.emit(
                    "session_created",
                    {
                        "role": "sub",
                        "session_id": sub.session_id,
                        "backend": sub.backend,
                        "subgoal": action.subgoal,
                        "harness_mode": sub.harness_mode,
                        "parent_session_id": sub.parent_session_id,
                        "spawn_seq": sub.spawn_seq,
                    },
                    role="sub",
                    session_id=sub.session_id,
                )

                report, n_search_delta, hits, sub_snippet_corpus = self._run_sub(
                    sub=sub,
                    writer=writer,
                    subgoal=action.subgoal,
                    question=question,
                    sub_budget=sub_budget,
                    token_usage_total=token_usage_total,
                    search_state=search_state,
                    use_harness_tools=bool(
                        harness_rt is not None and sub.harness_mode == "tool_search"
                    ),
                    harness_rt=harness_rt,
                )
                n_search += n_search_delta
                all_hits.extend(hits)
                sub.close()

                if report is None:
                    report = SubReportNative(
                        subgoal=action.subgoal,
                        status="FAILED",
                        remaining_uncertainty="no report produced",
                    )

                report_event_payload = main_observation_report_entry(
                    report,
                    from_sub_session=sub.session_id,
                    subgoal=action.subgoal,
                    snippet_corpus=sub_snippet_corpus,
                )
                reports_for_main.append(report_event_payload)
                finding = ""
                if isinstance(report_event_payload.get("report"), dict):
                    finding = str(
                        report_event_payload["report"].get("answer_or_finding") or ""
                    )
                self.progress.main(
                    f"got report from {sub.session_id} "
                    f"status={report.status} "
                    f"finding={_short_console(finding, 100)} "
                    f"weak={bool(report_event_payload.get('suppressed_weak_report'))}"
                )
                if report_is_usable_for_main(report):
                    search_state = merge_search_state(
                        search_state,
                        report=report.to_legacy_dict(),
                        question=question,
                    )
                writer.emit(
                    "main_received_report",
                    {
                        **report_event_payload,
                        "search_state": _obs_search_state(
                            search_state, with_constraints=False
                        ),
                    },
                    role="main",
                    session_id=main.session_id,
                )

                will_force_answer = (
                    round_id >= self.max_main_rounds - 1
                    and not answered_by_main_action
                )
                # Reset Main harness between planning turns; skip when force-answer
                # follows immediately (that path resets once with reason=force_answer).
                if self.main_reset_harness_each_round and not will_force_answer:
                    harness_sid = main.reset_conversation(reason="post_spawn_report")
                    writer.emit(
                        "main_harness_reset",
                        {
                            "reason": "post_spawn_report",
                            "harness_epoch": main._harness_epoch,
                            "harness_session_id": harness_sid,
                            "n_reports": len(reports_for_main),
                            "n_history_summary": max(0, len(reports_for_main) - 1),
                        },
                        role="main",
                        session_id=main.session_id,
                    )

                if will_force_answer:
                    final_answer = self._force_main_answer(
                        main=main,
                        writer=writer,
                        token_usage_total=token_usage_total,
                        question=question,
                        reports_for_main=reports_for_main,
                        round_id=round_id,
                        search_state=search_state,
                    )
                    answered_by_main_action = True
                    break
            else:
                if reports_for_main and not answered_by_main_action:
                    final_answer = self._clean_final_answer(
                        best_span_from_reports(reports_for_main), reports_for_main
                    )
        finally:
            main.close()
            if harness_rt is not None:
                harness_rt.close()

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
        answer_visible = abd_hit  # same check; kept for report schema compatibility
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
        search_state: dict[str, Any] | None = None,
        use_harness_tools: bool = False,
        harness_rt: HarnessEpisodeRuntime | None = None,
    ):
        if use_harness_tools:
            return self._run_sub_harness_tools(
                sub=sub,
                writer=writer,
                subgoal=subgoal,
                question=question,
                sub_budget=sub_budget,
                token_usage_total=token_usage_total,
                search_state=search_state,
                harness_rt=harness_rt,
            )
        return self._run_sub_prompt_loop(
            sub=sub,
            writer=writer,
            subgoal=subgoal,
            question=question,
            sub_budget=sub_budget,
            token_usage_total=token_usage_total,
            search_state=search_state,
        )

    def _extract_harness_search_events(
        self, events: list[Any]
    ) -> list[dict[str, Any]]:
        """Best-effort parse of Harness session events into search call records."""
        out: list[dict[str, Any]] = []
        for ev in events or []:
            if not isinstance(ev, dict):
                continue
            et = str(ev.get("type") or "")
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            blob = json.dumps(ev, ensure_ascii=False)
            looks_search = (
                "search" in et.lower()
                or '"name":"search"' in blob
                or '"toolName":"search"' in blob
                or data.get("name") == "search"
                or data.get("toolName") == "search"
            )
            if not looks_search:
                continue
            args = data.get("arguments") or data.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"query": args}
            query = ""
            if isinstance(args, dict):
                query = str(args.get("query") or "")
            out.append(
                {
                    "event_type": et,
                    "query": query,
                    "raw": {
                        "type": et,
                        "name": data.get("name") or data.get("toolName"),
                    },
                }
            )
        return out

    def _run_sub_harness_tools(
        self,
        *,
        sub,
        writer: RawTrajectoryWriter,
        subgoal: str,
        question: str,
        sub_budget: int,
        token_usage_total: dict[str, int],
        search_state: dict[str, Any] | None = None,
        harness_rt: HarnessEpisodeRuntime | None = None,
    ):
        """Sub path: Harness owns the BM25 ``search`` tool loop."""
        calls_before = len(self.bridge.calls)
        if harness_rt is not None:
            budget_status = harness_rt.set_search_budget(
                session_id=sub.session_id, max_calls=sub_budget
            )
            writer.emit(
                "sub_search_budget",
                budget_status,
                role="sub",
                session_id=sub.session_id,
            )
        local_state = dict(search_state or empty_search_state(question))
        sub_obs = {
            "subgoal": subgoal,
            "tool_budget_remaining": sub_budget,
            "search_state": _obs_search_state(local_state, with_constraints=False),
            "known_facts": [],
            "tools": ["search", "submit_report"],
        }
        prompt = (
            "BrowseComp-Plus Sub retrieval task.\n"
            f"HARD LIMIT: call ``search`` at most {sub_budget} times.\n"
            + SUB_HARNESS_TASK_TAIL
            + "\n"
            + dumps_user_json(sub_obs)
        )
        writer.emit(
            "sub_input",
            {"observation": sub_obs, "mode": "harness_tools", "step": 0},
            role="sub",
            session_id=sub.session_id,
        )
        self.progress.sub(
            f"harness tool-loop budget={sub_budget} "
            f"subgoal={_short_console(subgoal, 100)}"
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
                "step": 0,
                "mode": "harness_tools",
                "n_harness_events": len(sub_turn.harness_events or []),
            },
            role="sub",
            session_id=sub.session_id,
        )

        new_calls = self.bridge.calls[calls_before:]
        hits_all: list[dict[str, Any]] = []
        snippet_parts: list[str] = []
        for record in new_calls:
            tool_payload = self.bridge.model_visible_tool_result(record)
            writer.emit(
                "tool_call",
                {
                    "name": "search",
                    "arguments": {"query": record.query_sent},
                    "call_id": record.call_id,
                    "identity_ok": record.identity_ok,
                    "via": "harness_tool",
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
            hits_all.extend(record.hits)
            for h in record.hits:
                snippet_parts.append(str(h.get("snippet") or ""))
            self.progress.sub(
                f"SEARCH q={_short_console(record.query_sent, 80)} "
                f"hits={len(record.hits)}"
            )

        parsed_events = self._extract_harness_search_events(
            list(sub_turn.harness_events or [])
        )
        if parsed_events:
            writer.emit(
                "harness_tool_events",
                {"events": parsed_events[:50], "n": len(parsed_events)},
                role="sub",
                session_id=sub.session_id,
            )

        n_search = len(new_calls)
        if n_search == 0 and sub_budget > 0 and not (sub_turn.error or "").strip():
            writer.emit(
                "sub_guard_force_search",
                {"reason": "harness_no_tool_call"},
                role="sub",
                session_id=sub.session_id,
            )
            nudge = (
                "You did not call ``search``. Call ``search`` at least once with a "
                "3-8 keyword query, then call ``submit_report`` with grounded quotes."
            )
            nudge_turn = sub.run(nudge)
            self._accumulate_usage(token_usage_total, nudge_turn.usage)
            writer.emit(
                "sub_output",
                {
                    "text": nudge_turn.text,
                    "backend": nudge_turn.backend,
                    "latency_s": nudge_turn.latency_s,
                    "usage": nudge_turn.usage,
                    "error": nudge_turn.error,
                    "step": "0.force_search",
                    "mode": "harness_tools",
                },
                role="sub",
                session_id=sub.session_id,
            )
            sub_turn = nudge_turn
            new_calls = self.bridge.calls[calls_before:]
            for record in new_calls[n_search:]:
                tool_payload = self.bridge.model_visible_tool_result(record)
                writer.emit(
                    "tool_call",
                    {
                        "name": "search",
                        "arguments": {"query": record.query_sent},
                        "call_id": record.call_id,
                        "identity_ok": record.identity_ok,
                        "via": "harness_tool",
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
                hits_all.extend(record.hits)
                for h in record.hits:
                    snippet_parts.append(str(h.get("snippet") or ""))
            n_search = len(new_calls)

        snippet_corpus = "\n".join(snippet_parts)
        accepted = harness_rt.get_accepted_report() if harness_rt is not None else None
        max_submit_retries = 2
        if accepted is None and not (sub_turn.error or "").strip():
            for retry_i in range(max_submit_retries):
                accepted = (
                    harness_rt.get_accepted_report() if harness_rt is not None else None
                )
                if accepted is not None:
                    break
                last_reject = (
                    harness_rt.get_last_reject() if harness_rt is not None else None
                )
                if n_search <= 0 and last_reject is None:
                    break
                writer.emit(
                    "sub_submit_report_retry",
                    {
                        "attempt": retry_i + 1,
                        "max_attempts": max_submit_retries,
                        "last_reject": last_reject,
                    },
                    role="sub",
                    session_id=sub.session_id,
                )
                retry_msg = build_submit_report_retry_prompt(
                    subgoal=subgoal,
                    last_reject=last_reject,
                    snippet_corpus=snippet_corpus,
                    attempt=retry_i + 1,
                )
                calls_at_retry = len(self.bridge.calls)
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
                        "step": f"0.submit_retry_{retry_i + 1}",
                        "mode": "harness_tools",
                        "n_harness_events": len(retry_turn.harness_events or []),
                    },
                    role="sub",
                    session_id=sub.session_id,
                )
                sub_turn = retry_turn
                if (sub_turn.error or "").strip():
                    break
                for record in self.bridge.calls[calls_at_retry:]:
                    tool_payload = self.bridge.model_visible_tool_result(record)
                    writer.emit(
                        "tool_call",
                        {
                            "name": "search",
                            "arguments": {"query": record.query_sent},
                            "call_id": record.call_id,
                            "identity_ok": record.identity_ok,
                            "via": "harness_tool",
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
                    hits_all.extend(record.hits)
                    for h in record.hits:
                        snippet_parts.append(str(h.get("snippet") or ""))
                n_search = len(self.bridge.calls[calls_before:])
                snippet_corpus = "\n".join(snippet_parts)
                accepted = (
                    harness_rt.get_accepted_report() if harness_rt is not None else None
                )

        if accepted is None and n_search > 0:
            writer.emit(
                "sub_guard_force_submit_report",
                {"reason": "no_accepted_submit_report", "after_retry": max_submit_retries},
                role="sub",
                session_id=sub.session_id,
            )

        snippet_corpus = "\n".join(snippet_parts)
        if accepted is not None:
            report = self._report_from_accepted_dict(accepted, default_subgoal=subgoal)
            writer.emit(
                "sub_report",
                {
                    **report.to_dict(),
                    "report_grounded": True,
                    "via": "submit_report_tool",
                },
                role="sub",
                session_id=sub.session_id,
            )
            self.progress.sub(
                f"submit_report OK finding={_short_console(report.answer_or_finding, 80)}"
            )
            return report, n_search, hits_all, snippet_corpus

        # Fallback: parse free text (usually weak); keep for diagnostics.
        report = self._finalize_sub_report(
            sub=sub,
            writer=writer,
            token_usage_total=token_usage_total,
            text=sub_turn.text,
            subgoal=subgoal,
            assess_dec=None,
            search_history=[
                {"query": c.query_sent, "n_hits": len(c.hits)} for c in new_calls
            ],
            snippet_corpus=snippet_corpus,
            step="harness_tools.final_fallback_text",
        )
        return report, n_search, hits_all, snippet_corpus

    @staticmethod
    def _report_from_accepted_dict(
        accepted: dict[str, Any], *, default_subgoal: str
    ) -> SubReportNative:
        from native_ma.protocol import EvidenceItem

        ev_items: list[EvidenceItem] = []
        for i, e in enumerate(accepted.get("evidence") or []):
            if not isinstance(e, dict):
                continue
            ev_items.append(
                EvidenceItem(
                    doc_id=str(e.get("doc_id") or ""),
                    title=str(e.get("title") or ""),
                    quote_or_snippet=str(e.get("quote_or_snippet") or ""),
                    source_rank=int(e.get("source_rank") or i),
                )
            )
        return SubReportNative(
            subgoal=str(accepted.get("subgoal") or default_subgoal),
            status=str(accepted.get("status") or "PARTIAL"),
            answer_or_finding=str(accepted.get("answer_or_finding") or ""),
            evidence=ev_items,
            remaining_uncertainty=str(accepted.get("remaining_uncertainty") or ""),
            suggested_next_hop=str(accepted.get("suggested_next_hop") or ""),
            claims=[str(c) for c in (accepted.get("claims") or []) if str(c).strip()],
            sources=[str(s) for s in (accepted.get("sources") or []) if str(s).strip()],
        )

    def _run_sub_prompt_loop(
        self,
        *,
        sub,
        writer: RawTrajectoryWriter,
        subgoal: str,
        question: str,
        sub_budget: int,
        token_usage_total: dict[str, int],
        search_state: dict[str, Any] | None = None,
    ):
        """Legacy Sub path: prompt-JSON SEARCH loop (MiniMax-direct / ablation)."""
        search_history: list[dict[str, Any]] = []
        hits_all: list[dict[str, Any]] = []
        snippet_corpus_parts: list[str] = []
        n_search = 0
        report = None
        max_steps = sub_budget * 2 + 2
        local_state = dict(search_state or empty_search_state(question))
        known_facts_accum: list[str] = []

        for step in range(max_steps):
            remaining = max(0, sub_budget - n_search)
            parse_retried = False
            sub_obs = sub_observation_payload(
                subgoal=subgoal,
                question=question,
                tool_budget=remaining,
                search_history=search_history,
                share_question=self.share_question_with_sub,
            )
            sub_obs["search_state"] = _obs_search_state(
                local_state, with_constraints=False
            )
            sub_obs["known_facts"] = known_facts_accum[:8]
            prompt = (
                "BrowseComp-Plus Sub observation (JSON).\n"
                + SUB_USER_HINT
                + "\nEmit SEARCH decision JSON (3-8 keyword query) or final REPORT JSON.\n"
                if step == 0
                else "Continue deep research. "
                + SUB_USER_HINT
                + "\nIf prior hits were weak, SEARCH again with a new angle or named entity.\n"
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
            self.progress.sub(
                f"step={step} reply backend={sub_turn.backend} "
                f"latency={sub_turn.latency_s:.1f}s "
                f"text={_short_console(sub_turn.text)}"
            )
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
            if decision is None and n_search == 0 and remaining > 0 and not parse_retried:
                retry_msg = (
                    "Invalid: reply was not valid JSON. Output ONLY one JSON object "
                    '(no thinking tags, no markdown): '
                    '{"known_facts":[],"information_gap":"...","search_intent":"explore",'
                    '"query":"<3-8 keywords>","next_action":"SEARCH"}'
                )
                writer.emit(
                    "sub_json_retry",
                    {"reason": "parse_error_before_search"},
                    role="sub",
                    session_id=sub.session_id,
                )
                retry_turn = sub.run(retry_msg)
                parse_retried = True
                self._accumulate_usage(token_usage_total, retry_turn.usage)
                writer.emit(
                    "sub_output",
                    {
                        "text": retry_turn.text,
                        "backend": retry_turn.backend,
                        "latency_s": retry_turn.latency_s,
                        "usage": retry_turn.usage,
                        "error": retry_turn.error,
                        "step": f"{step}.json_retry",
                    },
                    role="sub",
                    session_id=sub.session_id,
                )
                decision = parse_sub_search_decision(retry_turn.text)
                if decision is not None:
                    sub_turn = retry_turn

            wants_search = (
                decision is not None
                and decision.next_action == "SEARCH"
                and bool(decision.query)
            )

            if looks_like_report(sub_turn.text) and not wants_search:
                # Force at least one SEARCH when budget remains.
                if n_search == 0 and remaining > 0:
                    writer.emit(
                        "sub_guard_force_search",
                        {"reason": "report_before_any_search"},
                        role="sub",
                        session_id=sub.session_id,
                    )
                    decision = SubSearchDecision(
                        known_facts=[],
                        information_gap="need corpus evidence before report",
                        search_intent="explore distinctive keywords",
                        query=self._fallback_query(subgoal, question, local_state),
                        next_action="SEARCH",
                    )
                    wants_search = True
                else:
                    report = self._finalize_sub_report(
                        sub=sub,
                        writer=writer,
                        token_usage_total=token_usage_total,
                        text=sub_turn.text,
                        subgoal=subgoal,
                        assess_dec=decision,
                        search_history=search_history,
                        snippet_corpus="\n".join(snippet_corpus_parts),
                        step=f"{step}.early_report",
                    )
                    break

            if decision is None:
                if looks_like_report(sub_turn.text) and not (
                    n_search == 0 and remaining > 0
                ):
                    report = self._finalize_sub_report(
                        sub=sub,
                        writer=writer,
                        token_usage_total=token_usage_total,
                        text=sub_turn.text,
                        subgoal=subgoal,
                        assess_dec=None,
                        search_history=search_history,
                        snippet_corpus="\n".join(snippet_corpus_parts),
                        step=f"{step}.early_report",
                    )
                    break
                if n_search == 0 and remaining > 0:
                    decision = SubSearchDecision(
                        known_facts=[],
                        information_gap="parse failed; still need search",
                        search_intent="fallback keyword explore",
                        query=self._fallback_query(subgoal, question, local_state),
                        next_action="SEARCH",
                    )
                    writer.emit(
                        "sub_guard_force_search",
                        {"reason": "parse_error_before_search"},
                        role="sub",
                        session_id=sub.session_id,
                    )
                else:
                    writer.emit(
                        "sub_parse_error",
                        {"text": (sub_turn.text or "")[:1000]},
                        role="sub",
                        session_id=sub.session_id,
                    )
                    break

            # Apply soft query policy (compress verbatim goals; no hypothesis prepend).
            if decision is not None and decision.next_action == "SEARCH":
                rewritten, note = enforce_query_policy(
                    decision.query,
                    goal=subgoal,
                    question=question,
                    search_state=local_state,
                    prepend_hypothesis=False,
                )
                if not rewritten.strip():
                    rewritten = self._fallback_query(subgoal, question, local_state)
                    note = (note + "+" if note else "") + "empty_to_fallback"
                if rewritten != decision.query or note:
                    writer.emit(
                        "sub_query_rewrite",
                        {
                            "original": decision.query,
                            "rewritten": rewritten,
                            "note": note,
                        },
                        role="sub",
                        session_id=sub.session_id,
                    )
                    decision.query = rewritten

            writer.emit(
                "sub_search_decision",
                decision.to_dict(),
                role="sub",
                session_id=sub.session_id,
            )

            if decision.next_action == "REPORT" or not decision.query:
                if n_search == 0 and remaining > 0:
                    decision.next_action = "SEARCH"
                    decision.query = self._fallback_query(
                        subgoal, question, local_state
                    )
                    writer.emit(
                        "sub_guard_force_search",
                        {"reason": "report_with_zero_searches", "query": decision.query},
                        role="sub",
                        session_id=sub.session_id,
                    )
                else:
                    report = self._finalize_sub_report(
                        sub=sub,
                        writer=writer,
                        token_usage_total=token_usage_total,
                        text=sub_turn.text,
                        subgoal=subgoal,
                        assess_dec=decision,
                        search_history=search_history,
                        snippet_corpus="\n".join(snippet_corpus_parts),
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
            self.progress.sub(
                f"SEARCH q={_short_console(decision.query, 80)} "
                f"hits={len(record.hits)} n_search={n_search}"
            )
            for h in record.hits:
                sn = str(h.get("snippet") or "")
                if sn:
                    snippet_corpus_parts.append(sn)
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
                + SUB_USER_HINT
                + "\nExtract short facts and docids from snippets.\n"
                "Reply with ONE JSON object: result_assessment={useful,new_facts,remaining_gap} "
                "and next_action=SEARCH|REPORT.\n"
                "If useful=false and budget remains, you MUST SEARCH again (new 3-8 word query).\n"
                "If REPORT: you MUST fill answer_or_finding AND claims (evidence-only is invalid).\n"
                + SUB_REPORT_TOOL_TAIL
                + "\n"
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
            if assess_dec is not None and assess_wants_search:
                rewritten, note = enforce_query_policy(
                    assess_dec.query,
                    goal=subgoal,
                    question=question,
                    search_state=local_state,
                    prepend_hypothesis=False,
                )
                if rewritten != assess_dec.query or note:
                    writer.emit(
                        "sub_query_rewrite",
                        {
                            "original": assess_dec.query,
                            "rewritten": rewritten,
                            "note": note,
                            "phase": "assess",
                        },
                        role="sub",
                        session_id=sub.session_id,
                    )
                    assess_dec.query = rewritten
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
                # Carry new_facts into hypotheses for the next loop turn.
                if assess_dec.result_assessment is not None:
                    ra = assess_dec.result_assessment
                    for fact in list(ra.new_facts or []) + list(assess_dec.known_facts or []):
                        s = str(fact).strip()
                        if s and s not in known_facts_accum:
                            known_facts_accum.append(s)
                    if search_history:
                        search_history[-1]["new_facts"] = list(ra.new_facts or [])[:5]
                        search_history[-1]["useful"] = bool(ra.useful)
                    local_state = merge_search_state(
                        local_state,
                        report={
                            "claims": list(ra.new_facts or [])
                            + list(assess_dec.known_facts or [])
                        },
                        question=question,
                    )
            if looks_like_report(assess_text) and not assess_wants_search:
                if self._premature_report_after_weak_hits(
                    assess_dec, n_search=n_search, sub_budget=sub_budget
                ):
                    writer.emit(
                        "sub_guard_force_search",
                        {"reason": "premature_report_after_weak_hits"},
                        role="sub",
                        session_id=sub.session_id,
                    )
                    continue
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=assess_text,
                    subgoal=subgoal,
                    assess_dec=assess_dec,
                    search_history=search_history,
                    snippet_corpus="\n".join(snippet_corpus_parts),
                    step=f"{step}.report",
                )
                break
            if assess_dec is not None and (
                assess_dec.next_action == "REPORT" or not assess_dec.query
            ):
                if self._premature_report_after_weak_hits(
                    assess_dec, n_search=n_search, sub_budget=sub_budget
                ):
                    writer.emit(
                        "sub_guard_force_search",
                        {"reason": "premature_report_after_weak_hits"},
                        role="sub",
                        session_id=sub.session_id,
                    )
                    continue
                report = self._finalize_sub_report(
                    sub=sub,
                    writer=writer,
                    token_usage_total=token_usage_total,
                    text=assess_text,
                    subgoal=subgoal,
                    assess_dec=assess_dec,
                    search_history=search_history,
                    snippet_corpus="\n".join(snippet_corpus_parts),
                    step=f"{step}.report",
                )
                break
            # else continue loop; next sub_input will include updated search_history

        return report, n_search, hits_all, "\n".join(snippet_corpus_parts)

    @staticmethod
    def _premature_report_after_weak_hits(
        assess_dec, *, n_search: int, sub_budget: int
    ) -> bool:
        """Block REPORT when hits were useless but search budget remains."""
        if assess_dec is None:
            return False
        if assess_dec.next_action != "REPORT" and assess_dec.query:
            return False
        ra = assess_dec.result_assessment
        if ra is not None and ra.useful:
            return False
        return max(0, sub_budget - n_search) > 0

    @staticmethod
    def _fallback_query(
        subgoal: str, question: str, search_state: dict[str, Any] | None
    ) -> str:
        q, _ = enforce_query_policy(
            subgoal or question,
            goal=subgoal,
            question=question,
            search_state=search_state,
            prepend_hypothesis=False,
        )
        return (q or question)[:180]

    @staticmethod
    def _clean_final_answer(answer: str, reports: list[dict[str, Any]]) -> str:
        ans = strip_think_blocks(answer or "").strip()
        if looks_like_invalid_main_answer(ans):
            ans = best_span_from_reports(reports)
        return (ans or "").strip()

    def _force_main_answer(
        self,
        *,
        main,
        writer: RawTrajectoryWriter,
        token_usage_total: dict[str, int],
        question: str,
        reports_for_main: list[dict[str, Any]],
        round_id: int,
        search_state: dict[str, Any] | None = None,
    ) -> str:
        guess = best_span_from_reports(reports_for_main)
        force_obs = main_observation_payload(
            question=question,
            reports=reports_for_main,
            budget=0,
            round_id=round_id,
            include_all_full=True,
        )
        force_obs["force_answer"] = True
        force_obs["search_state"] = _obs_search_state(search_state)
        force_user = (
            "Budget exhausted. You MUST ANSWER now. "
            "Reason over Sub claims/evidence, then output ONLY a succinct Exact Answer "
            "(name/title/date/number/short phrase) supported by those reports — "
            "not a copied paragraph. "
            'Output {"act_type":"ANSWER","answer":"<succinct Exact Answer>"}.\n'
            + dumps_user_json(force_obs)
        )
        self.progress.main(
            f"force ANSWER with {len(reports_for_main)} full reports …"
        )
        if self.main_reset_harness_each_round:
            harness_sid = main.reset_conversation(reason="force_answer")
            writer.emit(
                "main_harness_reset",
                {
                    "reason": "force_answer",
                    "harness_epoch": main._harness_epoch,
                    "harness_session_id": harness_sid,
                    "n_reports": len(reports_for_main),
                },
                role="main",
                session_id=main.session_id,
            )
        writer.emit(
            "main_input",
            {"observation": force_obs, "step": "final"},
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
        answer = self._clean_final_answer(force_act.answer, reports_for_main)
        self.progress.main(f"force ANSWER → {_short_console(answer, 80)}")
        if force_act.act_type != "ANSWER" or not answer:
            answer = guess or "unknown"
            force_act = MainActionNative(
                act_type="ANSWER",
                answer=answer,
                budget=MainBudget(max_search_calls=0),
            )
        else:
            force_act = MainActionNative(
                act_type="ANSWER",
                answer=answer,
                budget=MainBudget(max_search_calls=0),
            )
        writer.emit(
            "main_decision",
            {**force_act.to_dict(), "forced_final_answer": True},
            role="main",
            session_id=main.session_id,
        )
        return answer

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
        snippet_corpus: str = "",
        step: str,
    ):
        """Ensure REPORT has snippet-backed evidence; retry once if weak."""
        report = parse_sub_report_native(text, default_subgoal=subgoal)
        report = sanitize_report_against_snippets(report, snippet_corpus)
        if report_is_usable_for_main(report):
            writer.emit(
                "sub_report",
                {
                    **report.to_dict(),
                    "report_grounded": report_is_grounded_for_main(
                        report, snippet_corpus
                    ),
                    "report_has_substantive_conclusion": report_has_substantive_conclusion(
                        report
                    ),
                },
                role="sub",
                session_id=sub.session_id,
            )
            return report

        snippet_hint = snippet_corpus[-1200:] if snippet_corpus else ""
        retry_msg = (
            "Invalid REPORT: missing answer_or_finding and/or claims.\n"
            "Evidence-only REPORTs are rejected. Output ONE full REPORT JSON now with ALL fields:\n"
            "- answer_or_finding: short Exact-Answer-like span copied from snippets (required)\n"
            "- claims: 1-3 short facts, each tied to a docid (required)\n"
            "- evidence: [{doc_id, quote_or_snippet}] with quote_or_snippet copied verbatim\n"
            "- sources: docids\n"
            "- status: SUPPORTED|PARTIAL|FAILED\n"
            f"Subgoal: {subgoal}\n"
            f"Recent search history: {json.dumps(search_history[-3:], ensure_ascii=False)}\n"
        )
        if snippet_hint:
            retry_msg += f"Snippet tail for quoting:\n{snippet_hint}\n"
        retry_msg += "\n" + SUB_REPORT_TOOL_TAIL + "\n"
        writer.emit(
            "sub_report_retry",
            {"reason": "missing_conclusion_fields"},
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
        report = sanitize_report_against_snippets(report, snippet_corpus)

        if not report_is_usable_for_main(report):
            # Last resort: lift facts from assessment / history so Main is not empty-handed.
            facts = []
            if assess_dec is not None:
                facts.extend([str(x) for x in (assess_dec.known_facts or []) if str(x).strip()])
                ra = assess_dec.result_assessment
                if ra is not None:
                    facts.extend([str(x) for x in (ra.new_facts or []) if str(x).strip()])
            facts = [
                f
                for f in facts
                if f
                and not looks_like_uncertainty_prose(f)
                and len(f) <= MAX_MAIN_ANSWER_CHARS
            ][:3]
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
            {
                **report.to_dict(),
                "report_retry": True,
                "report_has_substantive_conclusion": report_has_substantive_conclusion(
                    report
                ),
            },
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
        dec = parse_sub_search_decision(text)
        if dec is not None and dec.result_assessment is not None:
            return text, dec, False
        # Direct REPORT without assessment → force assessment decision first.
        retry_msg = (
            "Invalid after tool result: you omitted result_assessment.\n"
            "Resend ONE JSON object only (no thinking tags):\n"
            'known_facts, information_gap, search_intent, '
            'result_assessment={useful,new_facts,remaining_gap}, '
            "next_action=SEARCH|REPORT"
            " (query required if SEARCH; 3-8 keywords). Do not output a bare REPORT yet."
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
