"""MultiAgentSearchWrapper: Main SPAWN ↔ Sub search/report ↔ Main ANSWER."""

from __future__ import annotations

from typing import Any, Optional

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools

from .main_agent import MainAgent
from .schemas import ActionAnswer, ActionSpawn, SpawnJob
from .search_state import empty_search_state, merge_search_state
from .sub_agent import SubAgent
from .trajectory import MultiAgentTrajectoryLogger


class MultiAgentSearchWrapper:
    """Orchestrates Main/Sub without modifying BrowseComp-Plus env internals."""

    def __init__(
        self,
        dual: Any,
        tools: BrowseCompPlusTools,
        evaluator: Optional[BrowseCompPlusEvaluator] = None,
        trajectory_dir: str = "trajectories/multi_agent",
        max_main_rounds: int = 3,
        initial_budget: int = 6,
        sub_max_turns: int = 4,
        max_jobs_per_spawn: int = 2,
        policy_versions: Optional[dict[str, int]] = None,
        lambda_cost: float = 0.05,
        cost_norm: float = 10.0,
        alpha_retrieval: float = 0.0,
        alpha_gold_doc: float = 0.0,
        alpha_entity_query: float = 0.0,
        alpha_hop: float = 0.0,
        alpha_novel_query: float = 0.0,
        alpha_answer: float = 1.0,
        alpha_step_progress: float = 0.0,
        ans_scale_without_gold_doc: float = 1.0,
        generate_fn=None,
        main_max_new_tokens: int = 512,
        sub_max_new_tokens: int = 1024,
        temperature: float = 0.3,
        main_temperature: Optional[float] = None,
        sub_temperature: Optional[float] = None,
        multihop_search: bool = False,
        enforce_query_guards: bool = True,
        save_full_trajectories: bool = True,
    ):
        self.dual = dual
        self.tools = tools
        self.evaluator = evaluator or BrowseCompPlusEvaluator(mode="exact_match")
        self.max_main_rounds = max_main_rounds
        self.initial_budget = initial_budget
        self.max_jobs_per_spawn = max_jobs_per_spawn
        self.policy_versions = policy_versions or {"main": 0, "sub": 0}
        self.lambda_cost = lambda_cost
        self.cost_norm = cost_norm
        self.alpha_retrieval = float(alpha_retrieval)
        self.alpha_gold_doc = float(alpha_gold_doc)
        self.alpha_entity_query = float(alpha_entity_query)
        self.alpha_hop = float(alpha_hop)
        self.alpha_novel_query = float(alpha_novel_query)
        self.alpha_answer = float(alpha_answer)
        self.alpha_step_progress = float(alpha_step_progress)
        self.ans_scale_without_gold_doc = float(ans_scale_without_gold_doc)
        self.multihop_search = bool(multihop_search)
        self.enforce_query_guards = bool(enforce_query_guards)
        compact = not bool(save_full_trajectories)
        self.logger = MultiAgentTrajectoryLogger(
            trajectory_dir,
            compact=compact,
            save_episodes=bool(save_full_trajectories),
            append_jsonl=bool(save_full_trajectories),
        )

        if generate_fn is None:

            def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
                return dual.generate(
                    role,
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )

        self.generate_fn = generate_fn
        main_t = float(
            temperature if main_temperature is None else main_temperature
        )
        sub_t = float(temperature if sub_temperature is None else sub_temperature)
        self.main = MainAgent(
            generate_fn=generate_fn,
            max_new_tokens=main_max_new_tokens,
            temperature=main_t,
        )
        self.sub = SubAgent(
            generate_fn=generate_fn,
            tools=tools,
            max_turns=sub_max_turns,
            max_new_tokens=sub_max_new_tokens,
            temperature=sub_t,
            multihop=self.multihop_search,
            enforce_query_guards=self.enforce_query_guards,
        )
        self.protocol_guard = False

    def enable_protocol_guard(self) -> None:
        """Force SPAWN when no reports yet; ANSWER after reports (smoke models)."""
        import json as _json

        if self.protocol_guard:
            return
        self.protocol_guard = True
        orig_act = self.main.act

        def guarded_act(obs):
            action, gen = orig_act(obs)
            reports = obs.get("reports") or []
            # First planner decision of an episode: no reports yet → SPAWN
            if not reports and not isinstance(action, ActionSpawn):
                action = ActionSpawn(
                    jobs=[SpawnJob(goal=str(obs["question"])[:200], budget="3")]
                )
                gen = {**gen, "text": _json.dumps(action.to_dict())}
            elif reports and not isinstance(action, ActionAnswer):
                claims = []
                for r in reports:
                    claims.extend((r.get("report") or {}).get("claims") or [])
                ans = claims[0] if claims else ""
                action = ActionAnswer(answer=ans)
                gen = {**gen, "text": _json.dumps(action.to_dict())}
            return action, gen

        self.main.act = guarded_act  # type: ignore[method-assign]

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        from rl.reward import (
            compute_episode_reward,
            compute_process_metrics,
            compute_step_progress,
            gold_in_retrieval_text,
            retrieval_texts_from_tool_calls,
        )

        question = task.get("question") or task.get("query")
        gold = task.get("answer") or task.get("gold_answer")
        if not question:
            raise ValueError("task.question required")
        if gold is None:
            raise ValueError("task.answer required for evaluation")

        episode_id = self.logger.new_episode()
        budget = int(self.initial_budget)
        fixed_reports = task.get("fixed_reports")
        use_fixed = bool(fixed_reports)
        reports: list[dict[str, Any]] = list(fixed_reports) if use_fixed else []
        state = (
            {"phase": "after_spawn", "spawned": len(reports)}
            if use_fixed
            else {"phase": "init", "spawned": 0}
        )
        search_state = empty_search_state(str(question))
        final_answer = ""
        saw_spawn = False
        saw_sub_search = False
        saw_sub_report = False
        sub_counter = 0
        n_search = 0
        n_get_document = 0
        spawn_count = 0
        search_depths: list[int] = []
        search_widths: list[int] = []
        rl_steps: list[dict[str, Any]] = []
        token_cost = 0
        retrieval_texts: list[str] = []
        all_tool_calls: list[dict[str, Any]] = []

        # Fixed-report Main-only: one ANSWER step; never call Sub.
        max_rounds = 1 if use_fixed else self.max_main_rounds
        for round_id in range(max_rounds):
            obs = {
                "question": question,
                "state": state,
                "search_state": search_state,
                "reports": reports,
                "budget": budget,
            }
            action, gen = self.main.act(obs)
            main_pv = int(self.policy_versions.get("main", 0))
            prompt_ids = list(gen.get("prompt_ids") or [])
            response_ids = list(gen.get("token_ids") or [])
            response_mask = [1] * len(response_ids)
            token_cost += len(response_ids)
            step = {
                "role": "main",
                "agent_id": "main",
                "round_id": round_id,
                "policy_version": main_pv,
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "response_mask": response_mask,
                "action": action.to_dict(),
            }
            rl_steps.append(step)
            self.logger.log(
                role="main",
                agent_id="main",
                round_id=round_id,
                observation=obs,
                action=action.to_dict(),
                policy_version=main_pv,
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=response_mask,
            )

            if isinstance(action, ActionAnswer):
                final_answer = action.answer
                break

            if use_fixed:
                # SPAWN under fixed evidence is a failed answer (no Sub re-roll).
                final_answer = ""
                break

            if isinstance(action, ActionSpawn):
                if not action.jobs:
                    action = ActionSpawn(
                        jobs=[SpawnJob(goal=question[:200], budget="3")]
                    )

                saw_spawn = True
                jobs = action.jobs[: self.max_jobs_per_spawn]
                search_widths.append(len(jobs))
                spawn_count += len(jobs)
                for job in jobs:
                    if budget <= 0:
                        break
                    try:
                        tool_budget = int(job.budget)
                    except (TypeError, ValueError):
                        tool_budget = 3
                    tool_budget = max(1, min(tool_budget, budget))

                    agent_id = f"sub_{sub_counter}"
                    sub_counter += 1
                    sub_obs = {
                        "goal": job.goal,
                        "context": {
                            "question": question,
                            "round_id": round_id,
                            "search_state": search_state,
                        },
                    }
                    sub_out = self.sub.run(
                        goal=job.goal,
                        context=sub_obs["context"],
                        tool_budget=tool_budget,
                        search_state=search_state,
                    )
                    if sub_out["n_search"] >= 1:
                        saw_sub_search = True
                    report = sub_out["report"]
                    # Strip training-chrome claims that Main may copy as answers.
                    if isinstance(report, dict) and report.get("claims"):
                        cleaned = [
                            c
                            for c in report["claims"]
                            if not str(c).lower().startswith("candidate entity")
                            and "under investigation" not in str(c).lower()
                        ]
                        if cleaned:
                            report = {**report, "claims": cleaned}
                    saw_sub_report = True
                    n_s = sub_out["n_search"]
                    n_g = sum(
                        1 for c in sub_out["tool_calls"] if c["name"] == "get_document"
                    )
                    n_search += n_s
                    n_get_document += n_g
                    search_depths.append(len(sub_out["tool_calls"]))
                    retrieval_texts.extend(
                        retrieval_texts_from_tool_calls(sub_out["tool_calls"])
                    )
                    all_tool_calls.extend(sub_out["tool_calls"])
                    sub_queries = [
                        str((tc.get("args") or {}).get("query") or "")
                        for tc in sub_out["tool_calls"]
                        if tc.get("name") == "search"
                    ]
                    search_state = merge_search_state(
                        search_state,
                        report=report if isinstance(report, dict) else None,
                        queries=sub_queries,
                        question=str(question),
                    )
                    reports.append(
                        {
                            "agent_id": agent_id,
                            "goal": job.goal,
                            "report": report,
                            "search_state": dict(search_state),
                        }
                    )
                    budget -= max(1, n_s + n_g)
                    state = {
                        "phase": "after_spawn",
                        "spawned": state.get("spawned", 0) + 1,
                        "last_sub": agent_id,
                    }
                    sub_pv = int(self.policy_versions.get("sub", 0))
                    sub_prompt = list(sub_out.get("prompt_ids") or [])
                    sub_resp = list(sub_out.get("response_ids") or [])
                    sub_mask = list(sub_out.get("response_mask") or [1] * len(sub_resp))
                    token_cost += sum(1 for m in sub_mask if m)
                    rl_steps.append(
                        {
                            "role": "sub",
                            "agent_id": agent_id,
                            "round_id": round_id,
                            "policy_version": sub_pv,
                            "prompt_ids": sub_prompt,
                            "response_ids": sub_resp,
                            "response_mask": sub_mask,
                            "action": {"action": "EXECUTE", "goal": job.goal},
                            "search_spans": list(sub_out.get("search_spans") or []),
                            "tool_calls": list(sub_out.get("tool_calls") or []),
                        }
                    )
                    self.logger.log(
                        role="sub",
                        agent_id=agent_id,
                        round_id=round_id,
                        observation=sub_obs,
                        action={"action": "EXECUTE", "goal": job.goal},
                        tool_calls=sub_out["tool_calls"],
                        report=report,
                        policy_version=sub_pv,
                        prompt_ids=sub_prompt,
                        response_ids=sub_resp,
                        response_mask=sub_mask,
                    )

                continue

        if not final_answer:
            obs = {
                "question": question,
                "state": {"phase": "force_answer"},
                "search_state": search_state,
                "reports": reports,
                "budget": budget,
            }
            action, gen = self.main.act(obs)
            main_pv = int(self.policy_versions.get("main", 0))
            prompt_ids = list(gen.get("prompt_ids") or [])
            response_ids = list(gen.get("token_ids") or [])
            response_mask = [1] * len(response_ids)
            token_cost += len(response_ids)
            rl_steps.append(
                {
                    "role": "main",
                    "agent_id": "main",
                    "round_id": self.max_main_rounds,
                    "policy_version": main_pv,
                    "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "response_mask": response_mask,
                    "action": action.to_dict()
                    if hasattr(action, "to_dict")
                    else {"action": "ANSWER", "answer": ""},
                }
            )
            if isinstance(action, ActionAnswer):
                final_answer = action.answer
            else:
                claims = []
                for r in reports:
                    claims.extend((r.get("report") or {}).get("claims") or [])
                final_answer = claims[0] if claims else ""

        response = (
            f"Explanation: Multi-agent synthesis from sub reports.\n"
            f"Exact Answer: {final_answer}\n"
            f"Confidence: 50%"
        )
        ev = self.evaluator.evaluate(question, response, str(gold))
        proc = compute_process_metrics(
            question=str(question),
            gold=str(gold),
            tool_calls=all_tool_calls,
            task=task,
            search_state=search_state,
        )
        step_prog = compute_step_progress(
            question=str(question),
            gold=str(gold),
            tool_calls=all_tool_calls,
            task=task,
        )
        # Per-sub step rewards for span-localized GRPO (local state per Sub run).
        for s in rl_steps:
            if s.get("role") != "sub":
                continue
            local = compute_step_progress(
                question=str(question),
                gold=str(gold),
                tool_calls=list(s.get("tool_calls") or []),
                task=task,
            )
            s["step_rewards"] = list(local.get("step_rewards") or [])
            s["step_progress"] = local
            # Drop bulky tool_calls from rl_steps before buffer (spans kept).
            s.pop("tool_calls", None)

        rb = compute_episode_reward(
            answer_score=float(ev.reward),
            n_search=n_search,
            n_get_document=n_get_document,
            spawn_count=spawn_count,
            lambda_cost=self.lambda_cost,
            cost_norm=self.cost_norm,
            retrieval_hit=float(proc["retrieval_hit"]),
            alpha_retrieval=self.alpha_retrieval,
            gold_doc_hit=float(proc["gold_doc_hit"]),
            alpha_gold_doc=self.alpha_gold_doc,
            entity_query_frac=float(proc["entity_query_frac"]),
            alpha_entity_query=self.alpha_entity_query,
            hop_occurred=float(proc["hop_occurred"]),
            alpha_hop=self.alpha_hop,
            novel_query_frac=float(proc["novel_query_frac"]),
            alpha_novel_query=self.alpha_novel_query,
            alpha_answer=self.alpha_answer,
            step_progress_sum=float(step_prog.get("episode_progress") or 0.0),
            alpha_step_progress=self.alpha_step_progress,
            ans_scale_without_gold_doc=self.ans_scale_without_gold_doc,
            n_hypotheses=int(proc["n_hypotheses"]),
            extras={"process": proc, "step_progress": step_prog},
        )
        # stamp episode reward onto rl steps
        for s in rl_steps:
            s["reward"] = rb.reward
            s["episode_progress"] = float(step_prog.get("episode_progress") or 0.0)
            s["any_gold_doc_new"] = float(step_prog.get("any_gold_doc_new") or 0.0)

        self.logger.log(
            role="main",
            agent_id="main",
            round_id=self.max_main_rounds,
            observation={
                "question": question,
                "state": {"phase": "done"},
                "reports": reports,
                "budget": budget,
            },
            action={"action": "ANSWER", "answer": final_answer},
            reward=float(rb.reward),
            policy_version=int(self.policy_versions.get("main", 0)),
        )
        path = self.logger.save_episode(
            meta={
                "query_id": task.get("query_id"),
                "question": question,
                "gold_answer": gold,
                "final_answer": final_answer,
                "answer_score": rb.answer_score,
                "retrieval_hit": rb.retrieval_hit,
                "gold_doc_hit": rb.gold_doc_hit,
                "entity_query_frac": rb.entity_query_frac,
                "hop_occurred": rb.hop_occurred,
                "novel_query_frac": rb.novel_query_frac,
                "episode_progress": float(step_prog.get("episode_progress") or 0.0),
                "any_gold_doc_new": float(step_prog.get("any_gold_doc_new") or 0.0),
                "step_progress": step_prog,
                "cost": rb.cost,
                "reward": rb.reward,
                "process": proc,
                "saw_spawn": saw_spawn,
                "saw_sub_search": saw_sub_search,
                "saw_sub_report": saw_sub_report,
                "n_reports": len(reports),
                "n_search": n_search,
                "n_get_document": n_get_document,
                "spawn_count": spawn_count,
                "token_cost": token_cost,
                "search_depth": search_depths,
                "search_width": search_widths,
                "search_state": search_state,
                "multihop_search": self.multihop_search,
                "policy_versions": dict(self.policy_versions),
            }
        )
        return {
            "episode_id": episode_id,
            "final_answer": final_answer,
            "answer_score": rb.answer_score,
            "retrieval_hit": rb.retrieval_hit,
            "gold_doc_hit": rb.gold_doc_hit,
            "entity_query_frac": rb.entity_query_frac,
            "hop_occurred": rb.hop_occurred,
            "novel_query_frac": rb.novel_query_frac,
            "process": proc,
            "step_progress": step_prog,
            "episode_progress": float(step_prog.get("episode_progress") or 0.0),
            "any_gold_doc_new": float(step_prog.get("any_gold_doc_new") or 0.0),
            "reward": float(rb.reward),
            "cost": rb.cost,
            "search_state": search_state,
            "reports": reports,
            "trajectory_path": str(path),
            "saw_spawn": saw_spawn,
            "saw_sub_search": saw_sub_search,
            "saw_sub_report": saw_sub_report,
            "steps": len(self.logger.steps),
            "rl_steps": rl_steps,
            "n_search": n_search,
            "n_get_document": n_get_document,
            "spawn_count": spawn_count,
            "token_cost": token_cost,
            "search_depth": search_depths,
            "search_width": search_widths,
            "query_id": task.get("query_id"),
        }
