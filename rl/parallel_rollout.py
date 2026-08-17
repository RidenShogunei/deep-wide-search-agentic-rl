"""Multi-GPU parallel rollouts for AlternatingTrainer (inference only).

Main process saves adapters, moves the training DualLoRA to CPU, spawns one
worker process per GPU, then gathers episode results for GRPO on the train GPU.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any


def _worker_entry(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Run a shard of (task, group_id, k) jobs on one GPU. Returns episode dicts."""
    # Restrict visibility before importing torch CUDA bindings in this process.
    gpu = str(payload["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    import sys

    root = Path(payload["root"])
    sys.path.insert(0, str(root))

    from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
    from envs.browsecomp_plus.tools import BrowseCompPlusTools
    from multi_agent.dual_lora import DualLoRAModel
    from multi_agent.wrapper import MultiAgentSearchWrapper
    from rl.reward import resolve_reward_kwargs

    cfg = payload["cfg"]
    jobs = payload["jobs"]  # list of {task, group_id, sample_k}
    device = "cuda:0"  # local after CUDA_VISIBLE_DEVICES remap

    dual = DualLoRAModel(
        model_path=str(payload["model_path"]),
        device=device,
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )
    main_ad = Path(payload["main_adapter"])
    sub_ad = Path(payload["sub_adapter"])
    if main_ad.exists():
        dual.load_adapter("main", main_ad)
    if sub_ad.exists():
        dual.load_adapter("sub", sub_ad)
    dual.model.eval()

    tools = BrowseCompPlusTools.from_bm25(
        index_path=Path(cfg["index_path"]),
        browsecomp_plus_root=Path(cfg["browsecomp_plus_root"]),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
        include_get_document=bool(cfg.get("include_get_document", False)),
        auto_append_documents=int(cfg.get("auto_append_documents", 0)),
        doc_max_tokens=int(cfg.get("doc_max_tokens", 2048)),
        passage_window=str(cfg.get("passage_window", "head")),
    )
    evaluator = BrowseCompPlusEvaluator(
        mode=str(cfg.get("evaluator_mode", "exact_match"))
    )

    def generate_fn(role, messages, max_new_tokens=1024, temperature=0.3):
        return dual.generate(
            role,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    rw = resolve_reward_kwargs(cfg, profile=payload.get("reward_profile"))
    traj_dir = Path(cfg.get("trajectory_dir", "trajectories/rl")) / f"rollout_gpu{gpu}"
    wrapper = MultiAgentSearchWrapper(
        dual=dual,
        tools=tools,
        evaluator=evaluator,
        trajectory_dir=str(traj_dir),
        max_main_rounds=int(cfg.get("max_main_rounds", 3)),
        initial_budget=int(cfg.get("initial_budget", 6)),
        sub_max_turns=int(cfg.get("sub_max_turns", 4)),
        max_jobs_per_spawn=int(cfg.get("max_jobs_per_spawn", 2)),
        policy_versions=dict(payload.get("policy_versions") or {"main": 0, "sub": 0}),
        lambda_cost=float(cfg.get("lambda_cost", 0.05)),
        cost_norm=float(cfg.get("cost_norm", 10.0)),
        alpha_retrieval=rw["alpha_retrieval"],
        alpha_gold_doc=rw["alpha_gold_doc"],
        alpha_entity_query=rw["alpha_entity_query"],
        alpha_hop=rw["alpha_hop"],
        alpha_novel_query=rw["alpha_novel_query"],
        alpha_answer=rw["alpha_answer"],
        alpha_step_progress=rw["alpha_step_progress"],
        ans_scale_without_gold_doc=rw["ans_scale_without_gold_doc"],
        generate_fn=generate_fn,
        main_max_new_tokens=int(cfg.get("main_max_new_tokens", 512)),
        sub_max_new_tokens=int(cfg.get("sub_max_new_tokens", 1024)),
        temperature=float(cfg.get("temperature", 0.3)),
        multihop_search=bool(cfg.get("multihop_search", False)),
        enforce_query_guards=bool(cfg.get("enforce_query_guards", True)),
        save_full_trajectories=bool(cfg.get("save_full_trajectories", False)),
    )
    if bool(cfg.get("protocol_guard", False)):
        wrapper.enable_protocol_guard()

    outs: list[dict[str, Any]] = []
    wid = payload.get("worker_id", gpu)
    for j, job in enumerate(jobs):
        task = job["task"]
        gi = int(job["group_id"])
        k = int(job["sample_k"])
        print(
            f"  [rollout:w{wid}] {j+1}/{len(jobs)} "
            f"task={task.get('query_id')} group={gi} k={k}",
            flush=True,
        )
        try:
            out = wrapper.run(task)
            out["group_id"] = gi
            out["sample_k"] = k
            out["query_id"] = out.get("query_id") or task.get("query_id")
            outs.append(out)
            print(
                f"    [w{wid}] R={float(out.get('reward') or 0):.3f} "
                f"ans={out.get('answer_score')} "
                f"prog={float(out.get('episode_progress') or 0):.2f} "
                f"gnew={out.get('any_gold_doc_new', 0)} "
                f"search={out.get('n_search')}",
                flush=True,
            )
        except Exception as e:
            print(f"    [w{wid}] FAIL qid={task.get('query_id')}: {e}", flush=True)
            traceback.print_exc()
            outs.append(
                {
                    "group_id": gi,
                    "sample_k": k,
                    "query_id": task.get("query_id"),
                    "reward": 0.0,
                    "answer_score": 0.0,
                    "episode_progress": 0.0,
                    "any_gold_doc_new": 0.0,
                    "n_search": 0,
                    "spawn_count": 0,
                    "rl_steps": [],
                    "error": str(e),
                }
            )
    return outs


def parallel_collect_rollouts(
    *,
    root: Path,
    cfg: Any,
    model_path: str,
    main_adapter: Path,
    sub_adapter: Path,
    tasks: list[dict[str, Any]],
    group_size: int,
    rollout_gpus: list[str],
    policy_versions: dict[str, int],
    reward_profile: str | None = None,
) -> list[dict[str, Any]]:
    """Shard (task,k) jobs across GPUs; return flat list of episode results."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from omegaconf import OmegaConf

    # Flatten cfg to plain dict for pickling (do not resolve: task texts may
    # contain literal "${...}" that OmegaConf would treat as interpolations).
    if OmegaConf.is_config(cfg):
        cfg_dict = OmegaConf.to_container(cfg, resolve=False)
    else:
        cfg_dict = dict(cfg)
    assert isinstance(cfg_dict, dict)
    # Drop bulky eval task pool from worker payload (workers only need train jobs).
    cfg_dict.pop("eval_tasks", None)

    jobs: list[dict[str, Any]] = []
    for gi, task in enumerate(tasks):
        for k in range(group_size):
            jobs.append({"task": task, "group_id": gi, "sample_k": k})

    gpus = [str(g) for g in rollout_gpus]
    if not gpus:
        raise ValueError("rollout_gpus empty")
    shards: list[list[dict[str, Any]]] = [[] for _ in gpus]
    for i, job in enumerate(jobs):
        shards[i % len(gpus)].append(job)

    print(
        f"[parallel_rollout] jobs={len(jobs)} workers={len(gpus)} "
        f"gpus={gpus} profile={reward_profile} "
        f"main_ad={main_adapter} sub_ad={sub_adapter}",
        flush=True,
    )

    payloads = []
    for i, gpu in enumerate(gpus):
        if not shards[i]:
            continue
        payloads.append(
            {
                "gpu": gpu,
                "worker_id": i,
                "root": str(root),
                "cfg": cfg_dict,
                "model_path": model_path,
                "main_adapter": str(main_adapter),
                "sub_adapter": str(sub_adapter),
                "jobs": shards[i],
                "policy_versions": policy_versions,
                "reward_profile": reward_profile,
            }
        )

    results: list[dict[str, Any]] = []
    # spawn is required for CUDA
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=len(payloads), mp_context=ctx
    ) as ex:
        futs = {ex.submit(_worker_entry, p): p["gpu"] for p in payloads}
        for fut in as_completed(futs):
            gpu = futs[fut]
            try:
                part = fut.result()
                results.extend(part)
                print(f"[parallel_rollout] gpu={gpu} done n={len(part)}", flush=True)
            except Exception as e:
                print(f"[parallel_rollout] gpu={gpu} crashed: {e}", flush=True)
                traceback.print_exc()
                raise

    # Stable order: group_id, sample_k
    results.sort(
        key=lambda r: (int(r.get("group_id") or 0), int(r.get("sample_k") or 0))
    )
    return results
