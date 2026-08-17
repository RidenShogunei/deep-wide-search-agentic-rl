"""Alternating Main/Sub trainer with veRL GRPO updates."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.wrapper import MultiAgentSearchWrapper
from rl.buffer import merge_role_batches, steps_to_role_episodes
from rl.evaluate import compute_eval_metrics, write_eval_json
from rl.grpo_verl import attach_behavior_logprobs
from rl.process_log import ProcessLogger
from rl.workers import WorkerGroup, build_worker_groups


class AlternatingTrainer:
    """Four modes: single | shared | independent | alternating."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.mode = str(cfg.get("exp", cfg.get("mode", "alternating"))).lower()
        self.root = Path(cfg.get("root", ".")).resolve()

        model_path = str(cfg.get("model_path") or "")
        if not model_path or not Path(model_path).exists():
            model_path = str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))

        self.main_group, self.sub_group, self.handle = build_worker_groups(
            mode=(
                "alternating"
                if self.mode in {"alternating", "sub_only", "main_only"}
                else (self.mode if self.mode != "single" else "shared")
            ),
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
        # Route B / OOM guard for GRPO forwards
        for wg in (self.main_group, self.sub_group):
            w = wg.worker
            w.grpo_max_seq_len = int(cfg.get("grpo_max_seq_len", 4096))
            w.grpo_max_response_len = int(cfg.get("grpo_max_response_len", 2048))
            w.grpo_microbatch_size = int(cfg.get("grpo_microbatch_size", 1))

        tools = BrowseCompPlusTools.from_bm25(
            index_path=Path(cfg.index_path),
            browsecomp_plus_root=Path(cfg.browsecomp_plus_root),
            k=int(cfg.get("top_k", 5)),
            snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
            include_get_document=bool(cfg.get("include_get_document", False)),
            auto_append_documents=int(cfg.get("auto_append_documents", 0)),
            doc_max_tokens=int(cfg.get("doc_max_tokens", 2048)),
            passage_window=str(cfg.get("passage_window", "head")),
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
        self.process_logger = ProcessLogger(
            self.outputs_dir / "process", name="rl_process"
        )
        self.ckpt_save_every = int(cfg.get("ckpt_save_every", 1))
        self.ckpt_keep_best = bool(cfg.get("ckpt_keep_best", True))
        self._best_eval_acc = -1.0
        self._phase_tag = "train"

        self._single_runner = None
        if self.mode == "single":
            self._init_single_runner()
        self._fixed_reports = self._load_fixed_reports()

    def _load_fixed_reports(self) -> dict[str, list[dict[str, Any]]]:
        """Optional query_id → fixed Sub reports for Main-only / fixed-evidence rollouts."""
        path = self.cfg.get("fixed_reports_path")
        if not path:
            return {}
        p = Path(str(path))
        if not p.is_absolute():
            p = self.root / p
        if not p.exists():
            print(f"[warn] fixed_reports_path missing: {p}")
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qid = str(rec.get("query_id") or "")
                reports = rec.get("reports") or []
                if qid and reports:
                    out[qid] = list(reports)
        print(f"[fixed_reports] loaded {len(out)} query_ids from {p}")
        return out

    def _attach_fixed_reports(self, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self._fixed_reports:
            return list(tasks)
        attached: list[dict[str, Any]] = []
        for t in tasks:
            qid = str(t.get("query_id") or "")
            reps = self._fixed_reports.get(qid)
            if not reps:
                continue
            row = dict(t)
            row["fixed_reports"] = reps
            attached.append(row)
        return attached

    def _maybe_save(
        self, group: WorkerGroup, path: str | Path, *, epoch: int, force: bool = False
    ) -> Optional[Path]:
        """Overwrite latest ckpt; only touch disk every ckpt_save_every epochs."""
        if (not force) and self.ckpt_save_every > 1 and (epoch + 1) % self.ckpt_save_every != 0:
            return None
        return group.save(path)

    def _policy_versions(self) -> dict[str, int]:
        return {
            "main": int(self.main_group.policy_version),
            "sub": int(self.sub_group.policy_version),
        }

    def _make_generate_fn(self):
        """Build generate_fn; Route B may wrap DualLoRA via ``rl.verl_bridge`` backend."""
        main_g, sub_g = self.main_group, self.sub_group
        handle = self.handle
        backend_kind = str(self.cfg.get("rollout_backend", "local_hf")).lower()

        if backend_kind in {"local", "local_hf", "hf", "dual"} and isinstance(
            handle, DualLoRAModel
        ):
            from rl.verl_bridge import LocalHFBackend

            backend = LocalHFBackend(handle)

            def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
                return backend.generate(
                    role,
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )

            return generate_fn

        if backend_kind in {"verl", "verl_server", "server"}:
            raise NotImplementedError(
                "rollout_backend=verl_server needs B2 wiring "
                "(LLMServerClient per role). See docs/ROUTE_B_VERL_BRIDGE.md"
            )

        def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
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

    def _attach_and_grpo(
        self, group: WorkerGroup, batch: list[dict[str, Any]], *, tag: str
    ) -> dict[str, float]:
        """Attach behavior old_logprobs then run one or more GRPO passes."""
        if not batch:
            return {"loss": 0.0, "mean_reward": 0.0, "n": 0.0, "skipped": 1.0}
        w = group.worker
        max_seq = int(getattr(w, "grpo_max_seq_len", 768) or 768)
        max_resp = int(getattr(w, "grpo_max_response_len", 384) or 384)
        peft = w._peft()
        if isinstance(w.model, DualLoRAModel):
            w.model.set_adapter(w.role)  # type: ignore[arg-type]
        attach_behavior_logprobs(
            peft,
            w.tokenizer,
            batch,
            w.device,
            max_seq_len=max_seq,
            max_response_len=max_resp,
            log_prefix=f"{tag}_behavior",
        )
        n_passes = max(1, int(self.cfg.get("grpo_passes", 1)))
        metrics: dict[str, float] = {}
        for p in range(n_passes):
            m = group.grpo_update(batch)
            metrics = dict(m)
            metrics["grpo_pass"] = float(p + 1)
            print(
                f"  [{tag}] grpo_pass={p + 1}/{n_passes} "
                f"loss={m.get('loss'):.6g} "
                f"|A|={m.get('mean_abs_advantage'):.4f} "
                f"kl={m.get('approx_kl'):.6g} "
                f"kl_post={m.get('approx_kl_post'):.6g} "
                f"frac_old={m.get('frac_with_old_logprobs'):.2f} "
                f"gn={m.get('grad_norm'):.4f} "
                f"trunc_seq={m.get('frac_trunc_seq', 0):.2f} "
                f"trunc_resp={m.get('frac_trunc_resp', 0):.2f} "
                f"seq_cap={int(m.get('max_seq_len') or max_seq)} "
                f"resp_cap={int(m.get('max_response_len') or max_resp)}",
                flush=True,
            )
        metrics["grpo_passes"] = float(n_passes)
        return metrics

    def _make_wrapper(self, reward_profile: str | None = None) -> MultiAgentSearchWrapper:
        from rl.reward import resolve_reward_kwargs

        dual_handle = self.handle if isinstance(self.handle, DualLoRAModel) else object()
        rw = resolve_reward_kwargs(self.cfg, profile=reward_profile)
        if reward_profile:
            print(
                f"  [reward] profile={reward_profile} "
                f"ans={rw['alpha_answer']} prog={rw['alpha_step_progress']} "
                f"gdoc={rw['alpha_gold_doc']} "
                f"ans_scale_no_gdoc={rw['ans_scale_without_gold_doc']}",
                flush=True,
            )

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
            alpha_retrieval=rw["alpha_retrieval"],
            alpha_gold_doc=rw["alpha_gold_doc"],
            alpha_entity_query=rw["alpha_entity_query"],
            alpha_hop=rw["alpha_hop"],
            alpha_novel_query=rw["alpha_novel_query"],
            alpha_answer=rw["alpha_answer"],
            alpha_step_progress=rw["alpha_step_progress"],
            ans_scale_without_gold_doc=rw["ans_scale_without_gold_doc"],
            generate_fn=self._make_generate_fn(),
            main_max_new_tokens=int(self.cfg.get("main_max_new_tokens", 512)),
            sub_max_new_tokens=int(self.cfg.get("sub_max_new_tokens", 1024)),
            temperature=float(self.cfg.get("temperature", 0.3)),
            main_temperature=(
                float(self.cfg.main_temperature)
                if self.cfg.get("main_temperature") is not None
                else None
            ),
            sub_temperature=(
                float(self.cfg.sub_temperature)
                if self.cfg.get("sub_temperature") is not None
                else None
            ),
            multihop_search=bool(self.cfg.get("multihop_search", False)),
            enforce_query_guards=bool(self.cfg.get("enforce_query_guards", True)),
            save_full_trajectories=bool(self.cfg.get("save_full_trajectories", False)),
        )
        if bool(self.cfg.get("protocol_guard", True)):
            wrapper.enable_protocol_guard()
        return wrapper

    def _init_single_runner(self):
        from agent_loop.browsecomp_plus_loop import LocalToolAgentRunner
        from rl.reward import compute_episode_reward

        worker = self.main_group.worker
        max_new = int(self.cfg.get("max_new_tokens", 128))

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
                            "role": role
                            if role in {"system", "user", "assistant"}
                            else "user",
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
        reward_profile: str | None = None,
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

        wrapper = self._make_wrapper(reward_profile=reward_profile)
        rollout_gpus = list(self.cfg.get("rollout_gpus") or [])
        if rollout_gpus and self.mode != "single":
            results, role_batch = self._collect_rollouts_parallel(
                tasks,
                freeze_main=freeze_main,
                freeze_sub=freeze_sub,
                reward_profile=reward_profile,
            )
            return results, role_batch

        for gi, task in enumerate(tasks):
            for k in range(self.group_size):
                print(
                    f"  [rollout] mode={self.mode} task={task.get('query_id')} "
                    f"group={gi} k={k} freeze_main={freeze_main} freeze_sub={freeze_sub} "
                    f"profile={reward_profile}"
                )
                out = wrapper.run(task)
                out["group_id"] = gi
                results.append(out)
                batches.append(steps_to_role_episodes(out, group_id=gi))
                self.process_logger.log_rollout(
                    {
                        "phase": self._phase_tag,
                        "mode": self.mode,
                        "freeze_main": freeze_main,
                        "freeze_sub": freeze_sub,
                        "reward_profile": reward_profile,
                        "query_id": out.get("query_id") or task.get("query_id"),
                        "group_id": gi,
                        "sample_k": k,
                        "reward": out.get("reward"),
                        "answer_score": out.get("answer_score"),
                        "retrieval_hit": out.get("retrieval_hit"),
                        "gold_doc_hit": out.get("gold_doc_hit"),
                        "entity_query_frac": out.get("entity_query_frac"),
                        "hop_occurred": out.get("hop_occurred"),
                        "novel_query_frac": out.get("novel_query_frac"),
                        "episode_progress": out.get("episode_progress"),
                        "any_gold_doc_new": out.get("any_gold_doc_new"),
                        "n_search": out.get("n_search"),
                        "spawn_count": out.get("spawn_count"),
                        "token_cost": out.get("token_cost"),
                        "final_answer": (out.get("final_answer") or "")[:160],
                        "process": out.get("process") or {},
                        "step_progress": out.get("step_progress") or {},
                        "search_state": out.get("search_state") or {},
                        "policy_versions": self._policy_versions(),
                    }
                )
                print(
                    f"    R={out['reward']:.3f} ans={out['answer_score']} "
                    f"gdoc={out.get('gold_doc_hit', 0)} "
                    f"prog={float(out.get('episode_progress') or 0):.2f} "
                    f"gnew={out.get('any_gold_doc_new', 0)} "
                    f"ent={float(out.get('entity_query_frac') or 0):.2f} "
                    f"hop={out.get('hop_occurred', 0)} "
                    f"hit={out.get('retrieval_hit', 0)} "
                    f"spawn={out['spawn_count']} search={out['n_search']}"
                )
        return results, merge_role_batches(batches)

    def _collect_rollouts_parallel(
        self,
        tasks: list[dict[str, Any]],
        *,
        freeze_main: bool,
        freeze_sub: bool,
        reward_profile: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        """Multi-GPU inference rollouts; GRPO stays on the trainer device."""
        import torch

        from rl.parallel_rollout import parallel_collect_rollouts

        rollout_gpus = [str(g) for g in (self.cfg.get("rollout_gpus") or [])]
        sync_dir = Path(
            self.cfg.get(
                "rollout_sync_dir",
                self.outputs_dir / "rollout_sync_adapters",
            )
        )
        sync_dir.mkdir(parents=True, exist_ok=True)

        # Sync latest Main+Sub adapters so alternating updates are visible to workers.
        if isinstance(self.handle, DualLoRAModel):
            self.handle.save_adapter("main", sync_dir)
            self.handle.save_adapter("sub", sync_dir)
            main_ad = sync_dir
            sub_ad = sync_dir
        else:
            main_ad = Path(str(self.cfg.get("main_adapter") or "checkpoints/bc_main"))
            sub_ad = Path(str(self.cfg.get("sub_adapter") or sync_dir))

        model_path = str(self.cfg.get("model_path") or "")
        if not model_path or not Path(model_path).exists():
            model_path = str(self.cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))

        train_dev = str(self.cfg.get("device", "cuda:0"))
        # Park training weights on train_device (must NOT overlap rollout_gpus).
        # Falls back to CPU only if train_device collides with a rollout GPU.
        train_idx = train_dev.split(":")[-1] if "cuda" in train_dev else None
        collide = train_idx is not None and train_idx in set(rollout_gpus)
        if collide:
            print(
                f"[parallel_rollout] WARN device={train_dev} overlaps rollout_gpus="
                f"{rollout_gpus}; parking model on CPU for rollout",
                flush=True,
            )
            if isinstance(self.handle, DualLoRAModel):
                self.handle.model.cpu()
                self.handle.device = torch.device("cpu")
            elif hasattr(self.handle, "cpu"):
                self.handle.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(
                f"[parallel_rollout] keep train model on {train_dev}; "
                f"rollout_gpus={rollout_gpus}",
                flush=True,
            )

        try:
            results = parallel_collect_rollouts(
                root=self.root,
                cfg=self.cfg,
                model_path=model_path,
                main_adapter=main_ad,
                sub_adapter=sub_ad,
                tasks=tasks,
                group_size=self.group_size,
                rollout_gpus=rollout_gpus,
                policy_versions=self._policy_versions(),
                reward_profile=reward_profile,
            )
        finally:
            # Ensure train model is on configured device for GRPO.
            if isinstance(self.handle, DualLoRAModel):
                self.handle.device = torch.device(
                    train_dev if torch.cuda.is_available() else "cpu"
                )
                self.handle.model.to(self.handle.device)
            elif hasattr(self.handle, "to"):
                self.handle.to(train_dev)

        batches: list[dict[str, list[dict[str, Any]]]] = []
        for out in results:
            gi = int(out.get("group_id") or 0)
            k = int(out.get("sample_k") or 0)
            batches.append(steps_to_role_episodes(out, group_id=gi))
            self.process_logger.log_rollout(
                {
                    "phase": self._phase_tag,
                    "mode": self.mode,
                    "freeze_main": freeze_main,
                    "freeze_sub": freeze_sub,
                    "reward_profile": reward_profile,
                    "parallel": True,
                    "query_id": out.get("query_id"),
                    "group_id": gi,
                    "sample_k": k,
                    "reward": out.get("reward"),
                    "answer_score": out.get("answer_score"),
                    "retrieval_hit": out.get("retrieval_hit"),
                    "gold_doc_hit": out.get("gold_doc_hit"),
                    "entity_query_frac": out.get("entity_query_frac"),
                    "hop_occurred": out.get("hop_occurred"),
                    "novel_query_frac": out.get("novel_query_frac"),
                    "episode_progress": out.get("episode_progress"),
                    "any_gold_doc_new": out.get("any_gold_doc_new"),
                    "n_search": out.get("n_search"),
                    "spawn_count": out.get("spawn_count"),
                    "token_cost": out.get("token_cost"),
                    "final_answer": (out.get("final_answer") or "")[:160],
                    "process": out.get("process") or {},
                    "step_progress": out.get("step_progress") or {},
                    "error": out.get("error"),
                    "policy_versions": self._policy_versions(),
                }
            )
            print(
                f"  [rollout] task={out.get('query_id')} group={gi} k={k} "
                f"R={float(out.get('reward') or 0):.3f} "
                f"prog={float(out.get('episode_progress') or 0):.2f} "
                f"gnew={out.get('any_gold_doc_new', 0)} "
                f"search={out.get('n_search')}",
                flush=True,
            )
        return results, merge_role_batches(batches)

    def train_epoch(
        self, tasks: list[dict[str, Any]], epoch: int = 0
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = {"epoch": epoch, "mode": self.mode}
        pool = self._attach_fixed_reports(tasks) if self._fixed_reports else list(tasks)
        if self.mode == "main_only" and self._fixed_reports and not pool:
            raise RuntimeError(
                "main_only requires fixed_reports_path with matching train query_ids"
            )
        n = min(self.tasks_per_step, len(pool))
        # Sample a fresh mini-batch each epoch (naive on-policy GRPO)
        rng = random.Random(int(self.cfg.get("seed", 0)) + int(epoch) * 1009)
        train_tasks = rng.sample(pool, n) if len(pool) >= n else list(pool)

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

        elif self.mode == "sub_only":
            # Freeze Main forever; only update Sub with gold-doc-centric rewards.
            print(f"[epoch {epoch}] Sub-only: freeze main → update sub")
            self._phase_tag = f"train_ep{epoch}_sub"
            self.main_group.freeze()
            results, role_batch = self.collect_rollouts(
                train_tasks,
                freeze_main=True,
                freeze_sub=False,
                reward_profile="sub",
            )
            self.sub_group.unfreeze()
            m_sub = self._attach_and_grpo(
                self.sub_group, role_batch.get("sub") or [], tag="sub"
            )
            metrics["sub_grpo"] = m_sub
            sub_path = self._maybe_save(
                self.sub_group,
                self.cfg.get("sub_ckpt_dir", "checkpoints/rl_sub"),
                epoch=epoch,
                force=(epoch == 0),
            )
            metrics["sub_ckpt"] = str(sub_path) if sub_path else "skipped"
            metrics["process_train"] = _aggregate_process(results)
            print(
                f"  sub updated v={self.sub_group.policy_version} "
                f"ckpt={metrics['sub_ckpt']}"
            )

        elif self.mode == "main_only":
            # Freeze Sub forever; fixed reports on tasks; Main ANSWER-only GRPO.
            print(f"[epoch {epoch}] Main-only: freeze sub → update main (fixed reports)")
            self._phase_tag = f"train_ep{epoch}_main"
            self.sub_group.freeze()
            results, role_batch = self.collect_rollouts(
                train_tasks,
                freeze_main=False,
                freeze_sub=True,
                reward_profile="main",
            )
            self.main_group.unfreeze()
            m_main = self._attach_and_grpo(
                self.main_group, role_batch.get("main") or [], tag="main"
            )
            metrics["main_grpo"] = m_main
            main_path = self._maybe_save(
                self.main_group,
                self.cfg.get("main_ckpt_dir", "checkpoints/rl_main"),
                epoch=epoch,
                force=(epoch == 0),
            )
            metrics["main_ckpt"] = str(main_path) if main_path else "skipped"
            metrics["sub_grpo"] = {"skipped": 1.0, "reason": "main_only"}
            metrics["sub_ckpt"] = "frozen"
            metrics["process_train"] = _aggregate_process(results)
            n_main = len(role_batch.get("main") or [])
            print(
                f"  main updated v={self.main_group.policy_version} "
                f"ckpt={metrics['main_ckpt']} main_rows={n_main}"
            )

        else:  # alternating (paper method) + optional warm sub_only_epochs
            sub_only_epochs = int(self.cfg.get("sub_only_epochs", 0) or 0)
            do_main = epoch >= sub_only_epochs

            # Step 1: freeze main, rollout, update sub
            print(
                f"[epoch {epoch}] Alternating step1: freeze main → update sub"
                + ("" if do_main else " (sub_only warm)")
            )
            self._phase_tag = f"train_ep{epoch}_sub"
            results_sub, role_batch_sub = self.collect_rollouts(
                train_tasks,
                freeze_main=True,
                freeze_sub=False,
                reward_profile="sub",
            )
            self.sub_group.unfreeze()
            self.main_group.freeze()
            m_sub = self._attach_and_grpo(
                self.sub_group, role_batch_sub.get("sub") or [], tag="sub"
            )
            metrics["sub_grpo"] = m_sub
            sub_path = self._maybe_save(
                self.sub_group,
                self.cfg.get("sub_ckpt_dir", "checkpoints/rl_sub"),
                epoch=epoch,
                force=(epoch == 0),
            )
            metrics["sub_ckpt"] = str(sub_path) if sub_path else "skipped"
            print(f"  sub updated v={self.sub_group.policy_version} ckpt={metrics['sub_ckpt']}")

            if do_main:
                # Step 2: freeze sub, fresh rollout, update main
                print(f"[epoch {epoch}] Alternating step2: freeze sub → update main")
                self._phase_tag = f"train_ep{epoch}_main"
                results_main, role_batch_main = self.collect_rollouts(
                    train_tasks,
                    freeze_main=False,
                    freeze_sub=True,
                    reward_profile="main",
                )
                self.main_group.unfreeze()
                self.sub_group.freeze()
                m_main = self._attach_and_grpo(
                    self.main_group, role_batch_main.get("main") or [], tag="main"
                )
                metrics["main_grpo"] = m_main
                main_path = self._maybe_save(
                    self.main_group,
                    self.cfg.get("main_ckpt_dir", "checkpoints/rl_main"),
                    epoch=epoch,
                    force=(epoch == 0),
                )
                metrics["main_ckpt"] = str(main_path) if main_path else "skipped"
                print(
                    f"  main updated v={self.main_group.policy_version} "
                    f"ckpt={metrics['main_ckpt']}"
                )
                results = results_main
                both = list(results_sub) + list(results_main)
                metrics["process_train"] = _aggregate_process(both)
            else:
                metrics["main_grpo"] = {"skipped": 1.0, "reason": "sub_only_epochs"}
                metrics["main_ckpt"] = "skipped_sub_only_warm"
                results = results_sub
                metrics["process_train"] = _aggregate_process(results_sub)

        metrics["last_rollout_n"] = len(results)
        metrics["policy_versions"] = self._policy_versions()
        return metrics

    def evaluate(self, tasks: list[dict[str, Any]], step: int = 0) -> dict[str, Any]:
        # Prefer held-out eval tasks if provided via cfg.eval_tasks / eval_task_pool
        eval_pool = list(getattr(self, "eval_task_pool", None) or []) or list(
            self.cfg.get("eval_tasks") or []
        ) or list(tasks)
        if self._fixed_reports:
            attached = self._attach_fixed_reports(eval_pool)
            if len(attached) < self.eval_n:
                # Expand from train pool so fixed-report eval has enough n.
                extra = self._attach_fixed_reports(list(tasks))
                seen = {str(t.get("query_id")) for t in attached}
                for t in extra:
                    qid = str(t.get("query_id") or "")
                    if qid in seen:
                        continue
                    attached.append(t)
                    seen.add(qid)
                    if len(attached) >= self.eval_n:
                        break
            if attached:
                eval_pool = attached
            elif self.mode == "main_only":
                print("[eval] warn: no fixed reports for eval_tasks; using raw tasks")
        eval_tasks = eval_pool[: self.eval_n]
        print(f"[eval] n={len(eval_tasks)} mode={self.mode}")
        # Eval uses one sample per task (no GRPO grouping)
        prev_gs = self.group_size
        self.group_size = 1
        self._phase_tag = f"eval_ep{step}"
        try:
            freeze_sub = self.mode == "main_only"
            freeze_main = self.mode == "sub_only"
            results, _ = self.collect_rollouts(
                eval_tasks,
                freeze_main=freeze_main,
                freeze_sub=freeze_sub,
                reward_profile=("main" if self.mode == "main_only" else None),
            )
        finally:
            self.group_size = prev_gs
        # For single, group_size may inflate; take unique? Keep all samples.
        metrics = compute_eval_metrics(results)
        metrics["process_eval"] = _aggregate_process(results)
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
        progress_ref: float | None = None
        progress_bad_streak = 0
        early_stop = bool(self.cfg.get("early_stop_on_progress", False))
        progress_floor = float(self.cfg.get("progress_early_stop_ratio", 0.8))
        for ep in range(self.epochs):
            print(f"===== epoch {ep} mode={self.mode} =====")
            m = self.train_epoch(tasks, epoch=ep)
            history.append(m)
            ev = self.evaluate(tasks, step=ep)
            m["eval"] = ev
            pt = m.get("process_train") or {}
            mean_prog = float(pt.get("mean_episode_progress") or 0.0)
            frac_gnew = float(pt.get("frac_any_gold_doc_new") or 0.0)
            self.process_logger.log_epoch(
                {
                    "epoch": ep,
                    "mode": self.mode,
                    "policy_versions": self._policy_versions(),
                    "process_train": m.get("process_train"),
                    "process_eval": ev.get("process_eval"),
                    "answer_accuracy": ev.get("answer_accuracy"),
                    "mean_reward": ev.get("mean_reward"),
                    "sub_grpo": m.get("sub_grpo"),
                    "main_grpo": m.get("main_grpo"),
                    "main_ckpt": m.get("main_ckpt"),
                    "sub_ckpt": m.get("sub_ckpt"),
                }
            )
            # Prefer answer accuracy when Main is trained; else progress if stepprog on.
            has_main_reward = self.cfg.get("main_reward") is not None
            use_progress_best = (
                float(self.cfg.get("alpha_step_progress", 0.0) or 0.0) > 0
                or (
                    self.cfg.get("sub_reward") is not None
                    and float(
                        (self.cfg.get("sub_reward") or {}).get("alpha_step_progress", 0)
                        or 0
                    )
                    > 0
                )
            ) and not has_main_reward
            metric_name = str(self.cfg.get("ckpt_best_metric") or "").strip().lower()
            if metric_name in {"answer", "acc", "answer_accuracy"}:
                score = float(ev.get("answer_accuracy") or 0.0)
            elif metric_name in {"progress", "gdoc", "frac_gnew"}:
                score = frac_gnew
            elif use_progress_best:
                score = frac_gnew
            else:
                score = float(ev.get("answer_accuracy") or 0.0)
            if self.ckpt_keep_best and score >= self._best_eval_acc:
                self._best_eval_acc = score
                self._save_best_ckpts(ep, score)
            if early_stop and use_progress_best:
                if progress_ref is None:
                    progress_ref = max(mean_prog, frac_gnew)
                    print(
                        f"[early_stop] progress_ref={progress_ref:.4f} "
                        f"(mean_prog={mean_prog:.4f} frac_gnew={frac_gnew:.4f})"
                    )
                else:
                    cur = max(mean_prog, frac_gnew)
                    if progress_ref > 1e-6 and cur < progress_floor * progress_ref:
                        progress_bad_streak += 1
                        print(
                            f"[early_stop] progress drop cur={cur:.4f} "
                            f"< {progress_floor}*{progress_ref:.4f} "
                            f"streak={progress_bad_streak}"
                        )
                    else:
                        progress_bad_streak = 0
                    if progress_bad_streak >= 2:
                        print(
                            f"[early_stop] stopping at epoch {ep}: "
                            "train progress below floor for 2 epochs"
                        )
                        break
        # final overwrite latest regardless of save_every
        self.main_group.save(self.cfg.get("main_ckpt_dir", "checkpoints/rl_main"))
        self.sub_group.save(self.cfg.get("sub_ckpt_dir", "checkpoints/rl_sub"))
        summary = {
            "mode": self.mode,
            "epochs": self.epochs,
            "elapsed_s": time.time() - t0,
            "history": history,
            "policy_versions": self._policy_versions(),
            "best_eval_acc": self._best_eval_acc,
        }
        out = self.outputs_dir / f"train_{self.mode}_summary.json"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"[train] summary → {out}")
        return summary

    def _save_best_ckpts(self, epoch: int, acc: float) -> None:
        main_src = Path(self.cfg.get("main_ckpt_dir", "checkpoints/rl_main"))
        sub_src = Path(self.cfg.get("sub_ckpt_dir", "checkpoints/rl_sub"))
        # Ensure latest weights on disk before copying best
        self.main_group.save(main_src)
        self.sub_group.save(sub_src)
        main_best = Path(self.cfg.get("main_ckpt_best_dir", str(main_src) + "_best"))
        sub_best = Path(self.cfg.get("sub_ckpt_best_dir", str(sub_src) + "_best"))
        for src, dst in ((main_src, main_best), (sub_src, sub_best)):
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        meta = {
            "epoch": epoch,
            "answer_accuracy": acc,
            "policy_versions": self._policy_versions(),
        }
        main_best.mkdir(parents=True, exist_ok=True)
        (main_best / "best_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"[ckpt] best@ep{epoch} acc={acc:.3f} → {main_best} / {sub_best}")


def _aggregate_process(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {}
    keys = [
        "answer_score",
        "reward",
        "retrieval_hit",
        "gold_doc_hit",
        "entity_query_frac",
        "hop_occurred",
        "novel_query_frac",
        "episode_progress",
        "any_gold_doc_new",
        "n_search",
        "spawn_count",
    ]
    out: dict[str, Any] = {"n": len(results)}
    for k in keys:
        vals = [float(r.get(k) or 0.0) for r in results]
        out[f"mean_{k}"] = sum(vals) / len(vals)
    out["frac_ans"] = sum(1 for r in results if float(r.get("answer_score") or 0) >= 0.5) / len(
        results
    )
    out["frac_gold_doc"] = sum(
        1 for r in results if float(r.get("gold_doc_hit") or 0) >= 0.5
    ) / len(results)
    out["frac_hop"] = sum(
        1 for r in results if float(r.get("hop_occurred") or 0) >= 0.5
    ) / len(results)
    out["frac_any_gold_doc_new"] = sum(
        1 for r in results if float(r.get("any_gold_doc_new") or 0) >= 0.5
    ) / len(results)
    return out
