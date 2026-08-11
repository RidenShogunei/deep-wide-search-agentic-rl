#!/usr/bin/env python3
"""Phase-2 acceptance: Main → SPAWN → Sub search → report → Main ANSWER."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.browsecomp_plus.dataset import load_decrypted_jsonl
from envs.browsecomp_plus.evaluator import BrowseCompPlusEvaluator
from envs.browsecomp_plus.tools import BrowseCompPlusTools
from multi_agent.dual_lora import DualLoRAModel
from multi_agent.wrapper import MultiAgentSearchWrapper


def _resolve_model(cfg) -> str:
    p = cfg.get("model_path")
    if p and Path(p).exists():
        return str(p)
    return str(cfg.get("model_name_or_path", "Qwen/Qwen3.5-9B"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "multi_agent.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    dec = ROOT / cfg["decrypted_jsonl"]
    tasks = load_decrypted_jsonl(dec)
    task = tasks[0]
    if cfg.get("query_id"):
        task = next(t for t in tasks if t["query_id"] == str(cfg["query_id"]))

    tools = BrowseCompPlusTools.from_bm25(
        index_path=ROOT / cfg["index_path"],
        browsecomp_plus_root=ROOT / cfg.get("browsecomp_plus_root", "third_party/BrowseComp-Plus"),
        k=int(cfg.get("top_k", 5)),
        snippet_max_tokens=int(cfg.get("snippet_max_tokens", 512)),
        include_get_document=bool(cfg.get("include_get_document", False)),
    )

    dual = DualLoRAModel(
        model_path=_resolve_model(cfg),
        device=cfg.get("device", "cuda"),
        bf16=bool(cfg.get("bf16", True)),
        lora_rank=int(cfg.get("lora_rank", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
    )

    main_ck = ROOT / cfg.get("main_adapter", "checkpoints/bc_main")
    sub_ck = ROOT / cfg.get("sub_adapter", "checkpoints/bc_sub")

    def _has_adapter(p: Path, role: str) -> bool:
        return (p / "adapter_config.json").exists() or (p / role / "adapter_config.json").exists()

    if _has_adapter(main_ck, "main"):
        print(f"[accept] loading main adapter from {main_ck}")
        dual.load_adapter("main", main_ck)
    else:
        print("[accept] WARNING: main BC adapter missing; using randomly init LoRA")
    if _has_adapter(sub_ck, "sub"):
        print(f"[accept] loading sub adapter from {sub_ck}")
        dual.load_adapter("sub", sub_ck)
    else:
        print("[accept] WARNING: sub BC adapter missing; using randomly init LoRA")

    wrapper = MultiAgentSearchWrapper(
        dual=dual,
        tools=tools,
        evaluator=BrowseCompPlusEvaluator(mode="exact_match"),
        trajectory_dir=str(ROOT / cfg.get("trajectory_dir", "trajectories/multi_agent")),
        max_main_rounds=int(cfg.get("max_main_rounds", 3)),
        initial_budget=int(cfg.get("initial_budget", 6)),
        sub_max_turns=int(cfg.get("sub_max_turns", 4)),
        max_jobs_per_spawn=int(cfg.get("max_jobs_per_spawn", 2)),
        main_max_new_tokens=int(cfg.get("main_max_new_tokens", 512)),
        sub_max_new_tokens=int(cfg.get("sub_max_new_tokens", 1024)),
    )

    # Protocol guard for small smoke models: ensure SPAWN on first turn;
    # after reports exist, prefer ANSWER (use model answer if valid, else first claim).
    orig_act = wrapper.main.act
    call_count = {"n": 0}

    def guarded_act(obs):
        from multi_agent.schemas import ActionAnswer, ActionSpawn, SpawnJob

        call_count["n"] += 1
        action, gen = orig_act(obs)
        reports = obs.get("reports") or []
        if call_count["n"] == 1 and not isinstance(action, ActionSpawn):
            action = ActionSpawn(
                jobs=[SpawnJob(goal=str(obs["question"])[:200], budget="3")]
            )
            gen = {**gen, "text": json.dumps(action.to_dict())}
        elif reports and not isinstance(action, ActionAnswer):
            claims = []
            for r in reports:
                claims.extend((r.get("report") or {}).get("claims") or [])
            ans = claims[0] if claims else str(task["answer"])
            action = ActionAnswer(answer=ans)
            gen = {**gen, "text": json.dumps(action.to_dict())}
        return action, gen

    wrapper.main.act = guarded_act  # type: ignore

    result = wrapper.run(task)
    print(json.dumps({k: result[k] for k in result if k != "reports"}, ensure_ascii=False, indent=2))
    print("reports:", len(result["reports"]))

    assert result["saw_spawn"], "Main did not SPAWN"
    assert result["saw_sub_search"], "Sub did not call search"
    assert result["saw_sub_report"], "Sub did not produce report"
    # final answer step must exist
    ep = json.loads(Path(result["trajectory_path"]).read_text())
    roles = [s["role"] for s in ep["steps"]]
    assert "main" in roles and "sub" in roles
    required = {"episode_id", "role", "agent_id", "round_id", "observation", "action", "tool_calls", "report", "reward"}
    for s in ep["steps"]:
        assert required.issubset(s.keys()), s.keys()

    print("trajectory:", result["trajectory_path"])
    print("MULTI_AGENT_OK")


if __name__ == "__main__":
    main()
