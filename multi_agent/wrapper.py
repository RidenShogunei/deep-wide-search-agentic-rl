"""MultiAgentSearchWrapper: Main SPAWN ↔ Sub search/report ↔ Main ANSWER."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools

from .dual_lora import DualLoRAModel
from .main_agent import MainAgent
from .schemas import ActionAnswer, ActionSpawn
from .sub_agent import SubAgent
from .trajectory import MultiAgentTrajectoryLogger


class MultiAgentSearchWrapper:
    """Orchestrates Main/Sub without modifying BrowseComp-Plus env internals."""

    def __init__(
        self,
        dual: DualLoRAModel,
        tools: BrowseCompPlusTools,
        evaluator: Optional[BrowseCompPlusEvaluator] = None,
        trajectory_dir: str = "trajectories/multi_agent",
        max_main_rounds: int = 3,
        initial_budget: int = 6,
        sub_max_turns: int = 4,
        max_jobs_per_spawn: int = 2,
    ):
        self.dual = dual
        self.tools = tools
        self.evaluator = evaluator or BrowseCompPlusEvaluator(mode="exact_match")
        self.max_main_rounds = max_main_rounds
        self.initial_budget = initial_budget
        self.max_jobs_per_spawn = max_jobs_per_spawn
        self.logger = MultiAgentTrajectoryLogger(trajectory_dir)

        def generate_fn(role, messages, max_new_tokens=256, temperature=0.3):
            return dual.generate(
                role, messages, max_new_tokens=max_new_tokens, temperature=temperature
            )

        self.main = MainAgent(generate_fn=generate_fn)
        self.sub = SubAgent(
            generate_fn=generate_fn,
            tools=tools,
            max_turns=sub_max_turns,
        )

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        question = task.get("question") or task.get("query")
        gold = task.get("answer") or task.get("gold_answer")
        if not question:
            raise ValueError("task.question required")
        if gold is None:
            raise ValueError("task.answer required for evaluation")

        episode_id = self.logger.new_episode()
        budget = int(self.initial_budget)
        reports: list[dict[str, Any]] = []
        state = {"phase": "init", "spawned": 0}
        final_answer = ""
        saw_spawn = False
        saw_sub_search = False
        saw_sub_report = False
        sub_counter = 0

        for round_id in range(self.max_main_rounds):
            obs = {
                "question": question,
                "state": state,
                "reports": reports,
                "budget": budget,
            }
            action, _gen = self.main.act(obs)
            self.logger.log(
                role="main",
                agent_id="main",
                round_id=round_id,
                observation=obs,
                action=action.to_dict(),
            )

            if isinstance(action, ActionAnswer):
                final_answer = action.answer
                break

            if isinstance(action, ActionSpawn):
                from .schemas import SpawnJob

                if not action.jobs:
                    action = ActionSpawn(
                        jobs=[SpawnJob(goal=question[:200], budget="3")]
                    )

                saw_spawn = True
                jobs = action.jobs[: self.max_jobs_per_spawn]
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
                        "context": {"question": question, "round_id": round_id},
                    }
                    sub_out = self.sub.run(
                        goal=job.goal,
                        context=sub_obs["context"],
                        tool_budget=tool_budget,
                    )
                    if sub_out["n_search"] >= 1:
                        saw_sub_search = True
                    report = sub_out["report"]
                    saw_sub_report = True
                    reports.append(
                        {
                            "agent_id": agent_id,
                            "goal": job.goal,
                            "report": report,
                        }
                    )
                    budget -= max(1, sub_out["n_search"] + sum(
                        1 for c in sub_out["tool_calls"] if c["name"] == "get_document"
                    ))
                    state = {
                        "phase": "after_spawn",
                        "spawned": state.get("spawned", 0) + 1,
                        "last_sub": agent_id,
                    }
                    self.logger.log(
                        role="sub",
                        agent_id=agent_id,
                        round_id=round_id,
                        observation=sub_obs,
                        action={"action": "EXECUTE", "goal": job.goal},
                        tool_calls=sub_out["tool_calls"],
                        report=report,
                    )

                # continue to next main round with updated reports
                continue

        if not final_answer:
            # last-chance answer from main
            obs = {
                "question": question,
                "state": {"phase": "force_answer"},
                "reports": reports,
                "budget": budget,
            }
            action, _ = self.main.act(obs)
            if isinstance(action, ActionAnswer):
                final_answer = action.answer
            else:
                # synthesize from reports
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
            reward=float(ev.reward),
        )
        path = self.logger.save_episode(
            meta={
                "query_id": task.get("query_id"),
                "question": question,
                "gold_answer": gold,
                "final_answer": final_answer,
                "reward": ev.reward,
                "saw_spawn": saw_spawn,
                "saw_sub_search": saw_sub_search,
                "saw_sub_report": saw_sub_report,
                "n_reports": len(reports),
            }
        )
        return {
            "episode_id": episode_id,
            "final_answer": final_answer,
            "reward": float(ev.reward),
            "reports": reports,
            "trajectory_path": str(path),
            "saw_spawn": saw_spawn,
            "saw_sub_search": saw_sub_search,
            "saw_sub_report": saw_sub_report,
            "steps": len(self.logger.steps),
        }
