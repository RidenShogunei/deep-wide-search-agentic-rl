"""Phase-3 / multihop reward: answer + process shaping - cost."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


@dataclass
class RewardBreakdown:
    answer_score: float
    cost: float
    reward: float
    n_search: int
    n_get_document: int
    spawn_count: int
    retrieval_hit: float = 0.0
    gold_doc_hit: float = 0.0
    entity_query_frac: float = 0.0
    hop_occurred: float = 0.0
    novel_query_frac: float = 0.0
    n_hypotheses: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def gold_in_retrieval_text(gold: str, texts: Iterable[str]) -> bool:
    """True if gold (or any `;`-separated segment) appears in any retrieval text."""
    blob = _normalize("\n".join(str(t) for t in texts if t))
    if not blob:
        return False
    g = _normalize(str(gold or ""))
    if not g:
        return False
    parts = [p.strip() for p in re.split(r"\s*;\s*", g) if p.strip()]
    if not parts:
        parts = [g]
    return any(p in blob for p in parts)


def retrieval_texts_from_tool_calls(tool_calls: list[dict[str, Any]]) -> list[str]:
    """Collect search / get_document / auto-appended passage text from Sub tool_calls."""
    out: list[str] = []
    for tc in tool_calls or []:
        name = tc.get("name") or ""
        summary = tc.get("result_summary")
        meta = tc.get("metadata") or {}
        if name == "search":
            if summary:
                out.append(str(summary))
            for row in meta.get("results") or []:
                if not isinstance(row, dict):
                    continue
                snip = row.get("snippet") or row.get("text") or ""
                passage = row.get("passage") or ""
                title = row.get("title") or ""
                if title or snip:
                    out.append(f"{title}\n{snip}")
                if passage:
                    out.append(str(passage))
            for row in meta.get("auto_appended") or []:
                if isinstance(row, dict) and row.get("passage"):
                    out.append(str(row["passage"]))
        elif name == "get_document":
            if summary:
                out.append(str(summary))
            if meta.get("passage"):
                out.append(str(meta["passage"]))
    return out


def docids_from_tool_calls(tool_calls: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for tc in tool_calls or []:
        if (tc.get("name") or "") != "search":
            continue
        for row in (tc.get("metadata") or {}).get("results") or []:
            if isinstance(row, dict) and row.get("docid") is not None:
                ids.add(str(row["docid"]))
    return ids


def queries_from_tool_calls(tool_calls: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for tc in tool_calls or []:
        if (tc.get("name") or "") != "search":
            continue
        q = (tc.get("args") or {}).get("query") or (tc.get("metadata") or {}).get(
            "query"
        )
        if q:
            out.append(str(q))
    return out


def gold_doc_ids_from_task(task: dict[str, Any] | None) -> set[str]:
    if not task:
        return set()
    ids: set[str] = set()
    for key in ("gold_docs", "evidence_docs"):
        for d in task.get(key) or []:
            if isinstance(d, dict):
                for k in ("docid", "id", "doc_id"):
                    if d.get(k) is not None:
                        ids.add(str(d[k]))
            else:
                ids.add(str(d))
    return ids


def compute_process_metrics(
    *,
    question: str,
    gold: str,
    tool_calls: list[dict[str, Any]],
    task: dict[str, Any] | None = None,
    search_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dense multihop process signals for reward + logging."""
    from multi_agent.search_state import is_entity_query, novel_token_fraction

    queries = queries_from_tool_calls(tool_calls)
    texts = retrieval_texts_from_tool_calls(tool_calls)
    docids = docids_from_tool_calls(tool_calls)
    gdocs = gold_doc_ids_from_task(task)

    retrieval_hit = 1.0 if gold_in_retrieval_text(gold, texts) else 0.0
    gold_doc_hit = 1.0 if (gdocs and (gdocs & docids)) else 0.0

    entity_flags = [is_entity_query(q, question) for q in queries]
    novel_fracs = [novel_token_fraction(q, question) for q in queries]
    entity_query_frac = (
        float(sum(entity_flags)) / len(entity_flags) if entity_flags else 0.0
    )
    novel_query_frac = (
        float(sum(novel_fracs)) / len(novel_fracs) if novel_fracs else 0.0
    )

    # hop: at least one non-entity then a later entity query
    hop = 0.0
    if len(entity_flags) >= 2:
        seen_explore = False
        for flag in entity_flags:
            if not flag:
                seen_explore = True
            elif seen_explore and flag:
                hop = 1.0
                break

    hyps = list((search_state or {}).get("hypotheses") or [])
    return {
        "retrieval_hit": retrieval_hit,
        "gold_doc_hit": gold_doc_hit,
        "entity_query_frac": entity_query_frac,
        "hop_occurred": hop,
        "novel_query_frac": novel_query_frac,
        "n_hypotheses": len(hyps),
        "n_queries": len(queries),
        "n_unique_docids": len(docids),
        "queries": queries[:12],
        "hypotheses": hyps[:5],
        "retrieved_gold_docids": sorted(gdocs & docids)[:8],
    }


def compute_step_progress(
    *,
    question: str,
    gold: str,
    tool_calls: list[dict[str, Any]],
    task: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-search incremental progress vs cumulative state.

    r_t = 1.0*gold_doc_new + 0.5*gold_ans_new + 0.3*true_hop_advance
    where true_hop_advance only fires when a gold_*_new also fires.
    """
    from multi_agent.search_state import is_entity_query

    gdocs = gold_doc_ids_from_task(task)
    seen_docs: set[str] = set()
    gold_ans_seen = False
    seen_explore = False
    steps: list[dict[str, Any]] = []
    search_i = -1

    for tc in tool_calls or []:
        if (tc.get("name") or "") != "search":
            continue
        search_i += 1
        q = str(
            (tc.get("args") or {}).get("query")
            or (tc.get("metadata") or {}).get("query")
            or ""
        )
        step_docids: set[str] = set()
        texts: list[str] = []
        summary = tc.get("result_summary")
        if summary:
            texts.append(str(summary))
        for row in (tc.get("metadata") or {}).get("results") or []:
            if not isinstance(row, dict):
                continue
            if row.get("docid") is not None:
                step_docids.add(str(row["docid"]))
            snip = row.get("snippet") or row.get("text") or ""
            title = row.get("title") or ""
            if title or snip:
                texts.append(f"{title}\n{snip}")

        new_gold_docs = (step_docids & gdocs) - seen_docs if gdocs else set()
        gold_doc_new = 1.0 if new_gold_docs else 0.0
        ans_in_step = gold_in_retrieval_text(gold, texts)
        gold_ans_new = 1.0 if (ans_in_step and not gold_ans_seen) else 0.0

        ent = bool(q) and is_entity_query(q, question)
        hop_point = bool(seen_explore and ent)
        true_hop_advance = (
            1.0 if (hop_point and (gold_doc_new >= 0.5 or gold_ans_new >= 0.5)) else 0.0
        )
        if not ent:
            seen_explore = True

        r_t = (
            1.0 * gold_doc_new
            + 0.5 * gold_ans_new
            + 0.3 * true_hop_advance
        )
        steps.append(
            {
                "step_index": search_i,
                "query": q[:200],
                "gold_doc_new": gold_doc_new,
                "gold_ans_new": gold_ans_new,
                "true_hop_advance": true_hop_advance,
                "r_t": float(r_t),
                "new_gold_docids": sorted(new_gold_docs)[:8],
            }
        )
        seen_docs |= step_docids
        if ans_in_step:
            gold_ans_seen = True

    episode_progress = float(sum(float(s["r_t"]) for s in steps))
    any_gold_doc_new = any(float(s["gold_doc_new"]) >= 0.5 for s in steps)
    return {
        "steps": steps,
        "episode_progress": episode_progress,
        "n_search_steps": len(steps),
        "any_gold_doc_new": float(1.0 if any_gold_doc_new else 0.0),
        "frac_steps_with_progress": (
            float(sum(1 for s in steps if float(s["r_t"]) > 0.0)) / len(steps)
            if steps
            else 0.0
        ),
        "step_rewards": [float(s["r_t"]) for s in steps],
    }


_REWARD_ALPHA_KEYS = (
    "alpha_retrieval",
    "alpha_gold_doc",
    "alpha_entity_query",
    "alpha_hop",
    "alpha_novel_query",
    "alpha_answer",
    "alpha_step_progress",
    "ans_scale_without_gold_doc",
)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    try:
        v = cfg.get(key, default)  # OmegaConf / SimpleNamespace-like
        return default if v is None else v
    except Exception:
        return getattr(cfg, key, default)


def resolve_reward_kwargs(
    cfg: Any, profile: str | None = None
) -> dict[str, float]:
    """Top-level reward alphas, optionally overridden by sub_reward / main_reward.

    profile:
      - None / \"default\": top-level only (eval / logging)
      - \"sub\": merge cfg.sub_reward
      - \"main\": merge cfg.main_reward
    """
    out: dict[str, float] = {
        "alpha_retrieval": float(_cfg_get(cfg, "alpha_retrieval", 0.0) or 0.0),
        "alpha_gold_doc": float(_cfg_get(cfg, "alpha_gold_doc", 0.0) or 0.0),
        "alpha_entity_query": float(_cfg_get(cfg, "alpha_entity_query", 0.0) or 0.0),
        "alpha_hop": float(_cfg_get(cfg, "alpha_hop", 0.0) or 0.0),
        "alpha_novel_query": float(_cfg_get(cfg, "alpha_novel_query", 0.0) or 0.0),
        "alpha_answer": float(_cfg_get(cfg, "alpha_answer", 1.0) or 1.0),
        "alpha_step_progress": float(_cfg_get(cfg, "alpha_step_progress", 0.0) or 0.0),
        "ans_scale_without_gold_doc": float(
            _cfg_get(cfg, "ans_scale_without_gold_doc", 1.0) or 1.0
        ),
    }
    nested_key = None
    if profile == "sub":
        nested_key = "sub_reward"
    elif profile == "main":
        nested_key = "main_reward"
    nested = _cfg_get(cfg, nested_key, None) if nested_key else None
    if nested is not None:
        for k in _REWARD_ALPHA_KEYS:
            v = _cfg_get(nested, k, None)
            if v is not None:
                out[k] = float(v)
    return out


def compute_episode_reward(
    answer_score: float,
    n_search: int = 0,
    n_get_document: int = 0,
    spawn_count: int = 0,
    lambda_cost: float = 0.05,
    cost_norm: float = 10.0,
    retrieval_hit: float = 0.0,
    alpha_retrieval: float = 0.0,
    gold_doc_hit: float = 0.0,
    alpha_gold_doc: float = 0.0,
    entity_query_frac: float = 0.0,
    alpha_entity_query: float = 0.0,
    hop_occurred: float = 0.0,
    alpha_hop: float = 0.0,
    novel_query_frac: float = 0.0,
    alpha_novel_query: float = 0.0,
    alpha_answer: float = 1.0,
    step_progress_sum: float = 0.0,
    alpha_step_progress: float = 0.0,
    ans_scale_without_gold_doc: float = 1.0,
    n_hypotheses: int = 0,
    extras: dict[str, Any] | None = None,
) -> RewardBreakdown:
    """R = alpha_answer*ans_eff + process terms - lambda * cost.

    process terms (all in [0,1] except n_hypotheses which is not rewarded directly):
      alpha_retrieval * retrieval_hit
      alpha_gold_doc * gold_doc_hit
      alpha_entity_query * entity_query_frac
      alpha_hop * hop_occurred
      alpha_novel_query * novel_query_frac
      alpha_step_progress * step_progress_sum   (sum of per-search r_t)

    If ans_scale_without_gold_doc < 1 and gold_doc_hit is false, answer_score is
    scaled down before alpha_answer (Main gate: less credit for guessing without evidence).
    """
    raw_tools = float(n_search + n_get_document)
    cost = raw_tools / max(cost_norm, 1e-6)
    r_hit = 1.0 if float(retrieval_hit) >= 0.5 else 0.0
    g_hit = 1.0 if float(gold_doc_hit) >= 0.5 else 0.0
    hop = 1.0 if float(hop_occurred) >= 0.5 else 0.0
    ent = max(0.0, min(1.0, float(entity_query_frac)))
    nov = max(0.0, min(1.0, float(novel_query_frac)))
    prog = max(0.0, float(step_progress_sum))
    scale = float(ans_scale_without_gold_doc)
    ans_eff = float(answer_score)
    if scale < 1.0 - 1e-12 and g_hit < 0.5:
        ans_eff = ans_eff * max(0.0, scale)
    reward = (
        float(alpha_answer) * ans_eff
        + float(alpha_retrieval) * r_hit
        + float(alpha_gold_doc) * g_hit
        + float(alpha_entity_query) * ent
        + float(alpha_hop) * hop
        + float(alpha_novel_query) * nov
        + float(alpha_step_progress) * prog
        - float(lambda_cost) * cost
    )
    ex = dict(extras or {})
    ex["step_progress_sum"] = prog
    ex["effective_answer_score"] = ans_eff
    ex["ans_scale_without_gold_doc"] = scale
    return RewardBreakdown(
        answer_score=float(answer_score),
        cost=cost,
        reward=float(reward),
        n_search=int(n_search),
        n_get_document=int(n_get_document),
        spawn_count=int(spawn_count),
        retrieval_hit=r_hit,
        gold_doc_hit=g_hit,
        entity_query_frac=ent,
        hop_occurred=hop,
        novel_query_frac=nov,
        n_hypotheses=int(n_hypotheses),
        extras=ex,
    )


def cost_from_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[int, int]:
    n_search = sum(1 for c in tool_calls if c.get("name") == "search")
    n_get = sum(1 for c in tool_calls if c.get("name") == "get_document")
    return n_search, n_get
