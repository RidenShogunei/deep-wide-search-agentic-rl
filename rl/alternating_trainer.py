"""Alternating Main/Sub trainer with veRL GRPO updates."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.wrapper import MultiAgentSearchWrapper
from rl.buffer import merge_role_batches, steps_to_role_episodes
from rl.evaluate import compute_eval_metrics, write_eval_json
from rl.workers import WorkerGroup, build_worker_groups


class AlternatingTrainer:
    """Four modes: single | shared | independent | alternating."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.mode = str(cfg.get("exp", cfg.get("mode", "alternating"))).lower()
        self.root = Path(cfg.get("root", ".")).resolve()

        model_path = str(cfg.model_path)
        if not Path(model_path).exists():
            model_path = str(cfg.get("model_name_or_path", model_path))

        self.main_group, self.sub_group, self.handle = build_worker_groups(
            mode=self.mode if self.mode != "single" else "shared",
            model_path=model_path,
            device=str(cfg.get("device", "cuda:0")),
            bf16=bool(cfg.get("bf16", True)),
            lora_rank=int(cfg.get("lora_rank", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
            learning_rate=float(cfg.get("learning_rate", 1e-5)),
            main_ckpt_dir=str(cfg.get("main_ckpt_dir", "checkpoints/rl_main")),
            sub_ckpt_dir=str(cfg.get("sub_ckpt_dir", "checkpoints/rl_sub")),
            shared_ckpt_dir=str(cfg.get("shared_ckpt_dir", "checkpoints/rl_shared")),
            main_adapter=cfg.get("main_adapter"),
            sub_adapter=cfg.get("sub_adapter"),
        )

        tools = BrowseCompPlusTools.from_bm25(
            index_path=Path(cfg.index_path),
            browsecomp_plus_root=Path(cfg.browsecomp_plus_root),
            k=int(cfg.get("top_k", 5)),
        )
        self.tools = tools
        self.evaluator = BrowseCompPlusEvaluator(
            mode=str(cfg.get("evaluator_mode", "exact_match"))
        )
        self.lambda_cost = float(cfg.get("lambda_cost", 0.05))
        self.cost_norm = float(cfg.get("cost_norm", 10.0))
        self.group_size = int(cfg.get("group_size", 2))
        self.tasks_per_step = int(cfg.get("tasks_per_step", 2))
        self.epochs = int(cfg.get("epochs", 1))
        self.eval_n = int(cfg.get("eval_n", 4))
        self.outputs_dir = Path(cfg.get("outputs_dir", "outputs"))
        self.trajectory_dir = str(cfg.get("trajectory_dir", "trajectories/rl"))

        self._single_runner = None
        if self.mode == "single":
            self._init_single_runner()

    def _policy_versions(self) -> dict[str, int]:
        return {
            "main": int(self.main_group.policy_version),
            "sub": int(self.sub_group.policy_version),
        }

    def _make_generate_fn(self):
        main_g, sub_g = self.main_group, self.sub_group
        handle = self.handle

        def generate_fn(role, messages, max_new_tokens=256, temperature=0.3):
            if isinstance(handle, DualLoRAModel):
                return handle.generate(
                    role,
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            # shared / single PeftModel
            worker = main_g.worker if role == "main" else sub_g.worker
            return worker.generate(
                messages, max_new_tokens=max_new_tokens, temperature=temperature
            )

        return generate_fn

    def _make_wrapper(self) -> MultiAgentSearchWrapper:
        dual_handle = self.handle if isinstance(self.handle, DualLoRAModel) else object()

        wrapper = MultiAgentSearchWrapper(
            dual=dual_handle,
            tools=self.tools,
            evaluator=self.evaluator,
            trajectory_dir=self.trajectory_dir,
            max_main_rounds=int(self.cfg.get("max_main_rounds", 3)),
            initial_budget=int(self.cfg.get("initial_budget", 6)),
            sub_max_turns=int(self.cfg.get("sub_max_turns", 4)),
            max_jobs_per_spawn=int(self.cfg.get("max_jobs_per_spawn", 2)),
            policy_versions=self._policy_versions(),
            lambda_cost=self.lambda_cost,
            cost_norm=self.cost_norm,
            generate_fn=self._make_generate_fn(),
        )
        if bool(self.cfg.get("protocol_guard", True)):
            wrapper.enable_protocol_guard()
        return wrapper

    def _init_single_runner(self):
        from agent_loop.browsecomp_plus_loop import LocalToolAgentRunner
        from rl.reward import compute_episode_reward

        worker = self.main_group.worker
        tokenizer = worker.tokenizer
        model = worker._peft()
        device = worker.device
        max_new = int(self.cfg.get("max_new_tokens", 128))

        @torch_no_grad_generate
        def generate_fn(messages, tools_schema):
            sys_parts = []
            if tools_schema:
                sys_parts.append(
                    "You can call tools using:\n"
                    '<tool_call>{"name":"search","arguments":{"query":"..."}}</tool_call>\n'
                    'or <tool_call>{"name":"get_document","arguments":{"docid":"..."}}</tool_call>\n'
                    "When ready, answer with Exact Answer: ..."
                )
            chat = []
            if sys_parts:
                chat.append({"role": "system", "content": "\n".join(sys_parts)})
            for m in messages:
                role = m.get("role", "user")
                if role == "tool":
                    chat.append(
                        {
                            "role": "user",
                            "content": f"[tool:{m.get('name','tool')}] {m.get('content','')[:3000]}",
                        }
                    )
                else:
                    chat.append(
                        {
                            "role": role if role in {"system", "user", "assistant"} else "user",
                            "content": m.get("content", ""),
                        }
                    )
            return worker.generate(chat, max_new_tokens=max_new, temperature=0.7)

        self._single_runner = LocalToolAgentRunner(
            tools=self.tools,
            generate_fn=generate_fn,
            evaluator=self.evaluator,
            max_turns=int(self.cfg.get("max_turns", 3)),
            trajectory_dir=self.trajectory_dir,
        )
        self._compute_episode_reward = compute_episode_reward

    def collect_rollouts(
        self,
        tasks: list[dict[str, Any]],
        *,
        freeze_main: bool = False,
        freeze_sub: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        if freeze_main:
            self.main_group.freeze()
        else:
            self.main_group.unfreeze()
        if freeze_sub:
            self.sub_group.freeze()
        else:
            self.sub_group.unfreeze()

        # Always eval mode for generation
        if isinstance(self.handle, DualLoRAModel):
            self.handle.model.eval()
        else:
            self.handle.eval()

        batches: list[dict[str, list[dict[str, Any]]]] = []
        results: list[dict[str, Any]] = []

        if self.mode == "single":
            assert self._single_runner is not None
            for gi, task in enumerate(tasks):
                for k in range(self.group_size):
                    ep = self._single_runner.run_episode(task)
                    # recompute cost-aware reward
                    n_search = sum(1 for c in ep["tool_calls"] if c["name"] == "search")
                    n_get = sum(
                        1 for c in ep["tool_calls"] if c["name"] == "get_document"
                    )
                    rb = self._compute_episode_reward(
                        answer_score=float(ep.get("reward", 0.0)),
                        n_search=n_search,
                        n_get_document=n_get,
                        lambda_cost=self.lambda_cost,
                        cost_norm=self.cost_norm,
                    )
                    ep["answer_score"] = rb.answer_score
                    ep["reward"] = float(rb.reward)
                    ep["cost"] = rb.cost
                    ep["n_search"] = n_search
                    ep["n_get_document"] = n_get
                    ep["spawn_count"] = 0
                    ep["token_cost"] = len(ep.get("response_ids") or [])
                    ep["search_depth"] = [ep.get("num_turns", 0)]
                    ep["search_width"] = [0]
                    ep["group_id"] = gi
                    ep["rl_steps"] = [
                        {
                            "role": "main",
                            "agent_id": "single",
                            "round_id": 0,
                            "policy_version": self.main_group.policy_version,
                            "prompt_ids": ep.get("prompt_ids") or [],
                            "response_ids": ep.get("response_ids") or [],
                            "response_mask": ep.get("response_mask")
                            or [1] * len(ep.get("response_ids") or []),
                            "reward": ep["reward"],
                        }
                    ]
                    results.append(ep)
                    batches.append(steps_to_role_episodes(ep, group_id=gi))
                    print(
                        f"  [single] task={task.get('query_id')} k={k} "
                        f"R={ep['reward']:.3f} ans={ep['answer_score']}"
                    )
            return results, merge_role_batches(batches)

        wrapper = self._make_wrapper()
        for gi, task in enumerate(tasks):
            for k in range(self.group_size):
                print(
                    f"  [rollout] mode={self.mode} task={task.get('query_id')} "
                    f"group={gi} k={k} freeze_main={freeze_main} freeze_sub={freeze_sub}"
                )
                out = wrapper.run(task)
                out["group_id"] = gi
                results.append(out)
                batches.append(steps_to_role_episodes(out, group_id=gi))
                print(
                    f"    R={out['reward']:.3f} ans={out['answer_score']} "
                    f"spawn={out['spawn_count']} search={out['n_search']} "
                    f"tok={out['token_cost']}"
                )
        return results, merge_role_batches(batches)

    def train_epoch(
        self, tasks: list[dict[str, Any]], epoch: int = 0
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = {"epoch": epoch, "mode": self.mode}
        n = min(self.tasks_per_step, len(tasks))
        train_tasks = tasks[:n]

        if self.mode == "single":
            results, role_batch = self.collect_rollouts(train_tasks)
            self.main_group.unfreeze()
            m = self.main_group.grpo_update(role_batch.get("main") or [])
            metrics["main_grpo"] = m
            path = self.main_group.save()
            metrics["main_ckpt"] = str(path)

        elif self.mode == "shared":
            # One stream: collect then GRPO once on concatenated main+sub tokens
            results, role_batch = self.collect_rollouts(train_tasks)
            combined = (role_batch.get("main") or []) + (role_batch.get("sub") or [])
            self.main_group.unfreeze()
            m = self.main_group.grpo_update(combined)
            metrics["shared_grpo"] = m
            path = self.main_group.save(self.cfg.get("shared_ckpt_dir", "checkpoints/rl_shared"))
            metrics["shared_ckpt"] = str(path)

        elif self.mode == "independent":
            # Both use latest; update Sub then Main sequentially (no freeze during rollout)
            results, role_batch = self.collect_rollouts(
                train_tasks, freeze_main=False, freeze_sub=False
            )
            self.sub_group.unfreeze()
            m_sub = self.sub_group.grpo_update(role_batch.get("sub") or [])
            metrics["sub_grpo"] = m_sub
            sub_path = self.sub_group.save()
            metrics["sub_ckpt"] = str(sub_path)

            self.main_group.unfreeze()
            m_main = self.main_group.grpo_update(role_batch.get("main") or [])
            metrics["main_grpo"] = m_main
            main_path = self.main_group.save()
            metrics["main_ckpt"] = str(main_path)

        else:  # alternating (paper method)
            # Step 1: freeze main, rollout, update sub
            print(f"[epoch {epoch}] Alternating step1: freeze main → update sub")
            results_sub, role_batch_sub = self.collect_rollouts(
                train_tasks, freeze_main=True, freeze_sub=False
            )
            self.sub_group.unfreeze()
            self.main_group.freeze()
            m_sub = self.sub_group.grpo_update(role_batch_sub.get("sub") or [])
            metrics["sub_grpo"] = m_sub
            sub_path = self.sub_group.save()
            metrics["sub_ckpt"] = str(sub_path)
            print(f"  sub updated v={self.sub_group.policy_version} ckpt={sub_path}")

            # Step 2: freeze sub, fresh rollout, update main
            print(f"[epoch {epoch}] Alternating step2: freeze sub → update main")
            results_main, role_batch_main = self.collect_rollouts(
                train_tasks, freeze_main=False, freeze_sub=True
            )
            self.main_group.unfreeze()
            self.sub_group.freeze()
            m_main = self.main_group.grpo_update(role_batch_main.get("main") or [])
            metrics["main_grpo"] = m_main
            main_path = self.main_group.save()
            metrics["main_ckpt"] = str(main_path)
            print(f"  main updated v={self.main_group.policy_version} ckpt={main_path}")
            results = results_main  # latest rollouts for logging

        metrics["last_rollout_n"] = len(results)
        metrics["policy_versions"] = self._policy_versions()
        return metrics

    def evaluate(self, tasks: list[dict[str, Any]], step: int = 0) -> dict[str, Any]:
        eval_tasks = tasks[: self.eval_n]
        print(f"[eval] n={len(eval_tasks)} mode={self.mode}")
        # Eval uses one sample per task (no GRPO grouping)
        prev_gs = self.group_size
        self.group_size = 1
        try:
            results, _ = self.collect_rollouts(
                eval_tasks, freeze_main=False, freeze_sub=False
            )
        finally:
            self.group_size = prev_gs
        # For single, group_size may inflate; take unique? Keep all samples.
        metrics = compute_eval_metrics(results)
        path = write_eval_json(
            metrics,
            self.outputs_dir,
            exp=self.mode,
            step=step,
            extra={"policy_versions": self._policy_versions()},
        )
        print(f"[eval] wrote {path}: {json.dumps(metrics)}")
        metrics["path"] = str(path)
        return metrics

    def fit(self, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        t0 = time.time()
        history: list[dict[str, Any]] = []
        for ep in range(self.epochs):
            print(f"===== epoch {ep} mode={self.mode} =====")
            m = self.train_epoch(tasks, epoch=ep)
            history.append(m)
            ev = self.evaluate(tasks, step=ep)
            m["eval"] = ev
        summary = {
            "mode": self.mode,
            "epochs": self.epochs,
            "elapsed_s": time.time() - t0,
            "history": history,
            "policy_versions": self._policy_versions(),
        }
        out = self.outputs_dir / f"train_{self.mode}_summary.json"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[train] summary → {out}")
        return summary


def torch_no_grad_generate(fn):
    """Marker / passthrough — generate already uses no_grad inside worker."""
    return fn
