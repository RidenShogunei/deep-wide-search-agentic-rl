"""Deterministic converter: raw / dsh sessions → derived SFT JSONL.

Primary path (v3): parse DeepSeek Harness ``session.jsonl.zstd`` into
``sub_dsh_sft`` / ``main_dsh_sft`` with native content blocks (text + tool-call).

Legacy fallback: ``raw.jsonl`` Main decisions + old Sub prompt-loop events
(marked ``path=legacy``). Does **not** emit BC ``<tool_call>`` XML as the
Harness Sub primary format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from native_ma import CONVERTER_VERSION, PROMPT_SCHEMA_VERSION, SCHEMA_VERSION
from native_ma.dsh_session_parse import (
    find_session_zstd,
    has_supervised_tool_target,
    iter_episode_traces,
    tools_snapshot,
)
from native_ma.protocol import (
    MAIN_SYSTEM_PROMPT,
    SUB_SYSTEM_PROMPT,
)


def _sample(
    *,
    kind: str,
    messages: list[dict[str, Any]],
    source_episode_id: str,
    source_event_id: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "kind": kind,
        "messages": messages,
        "source_episode_id": source_episode_id,
        "source_event_id": source_event_id,
        "schema_version": SCHEMA_VERSION,
        "converter_version": CONVERTER_VERSION,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
    }
    if extra:
        row.update(extra)
    return row


def _load_events(raw_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return events


def _build_dsh_messages(
    *,
    system: str,
    session_messages: list[dict[str, Any]],
    fallback_system: str = "",
) -> list[dict[str, Any]]:
    """Prepend system (Harness header preferred) then session turns."""
    sys_text = (system or "").strip() or (fallback_system or "").strip()
    out: list[dict[str, Any]] = []
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    for m in session_messages:
        role = m.get("role")
        if role == "assistant":
            out.append({"role": "assistant", "content": m.get("content")})
        elif role == "user":
            out.append({"role": "user", "content": m.get("content")})
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id") or "",
                    "name": m.get("name") or "",
                    "content": m.get("content") or "",
                }
            )
    return out


def _convert_from_dsh_sessions(
    traj_dir: Path,
    episode_id: str,
    *,
    require_submit_report: bool = True,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    traces = list(iter_episode_traces(traj_dir, episode_id))
    if not traces:
        return samples

    for tr in traces:
        if tr.role_hint == "sub" or tr.session_id.startswith("sub-"):
            if require_submit_report and tr.n_submit_report <= 0:
                continue
            if not has_supervised_tool_target(tr.messages):
                continue
            messages = _build_dsh_messages(
                system=tr.system,
                session_messages=tr.messages,
                fallback_system="",
            )
            if len(messages) < 2:
                continue
            samples.append(
                _sample(
                    kind="sub_dsh_sft",
                    messages=messages,
                    source_episode_id=episode_id,
                    source_event_id=tr.session_id,
                    extra={
                        "path": "dsh_session",
                        "tag": "dsh_sub",
                        "sub_session_id": tr.session_id,
                        "n_search": tr.n_search,
                        "n_submit_report": tr.n_submit_report,
                        "submit_report_accepted": tr.submit_report_accepted,
                        "tools_snapshot": tools_snapshot(tr.tools),
                        "source_zstd": str(tr.path),
                    },
                )
            )
        elif tr.role_hint == "main" or tr.session_id.startswith("main-"):
            # Main: keep turns that end with assistant text (SPAWN/ANSWER JSON).
            messages = _build_dsh_messages(
                system=tr.system,
                session_messages=tr.messages,
                fallback_system=MAIN_SYSTEM_PROMPT,
            )
            # Must have at least one assistant text target
            has_asst = any(m.get("role") == "assistant" for m in messages)
            if not has_asst:
                continue
            samples.append(
                _sample(
                    kind="main_dsh_sft",
                    messages=messages,
                    source_episode_id=episode_id,
                    source_event_id=tr.session_id,
                    extra={
                        "path": "dsh_session",
                        "tag": "dsh_main",
                        "main_session_id": tr.session_id,
                        "tools_snapshot": tools_snapshot(tr.tools),
                        "source_zstd": str(tr.path),
                    },
                )
            )
    return samples


def _convert_main_legacy(
    events: list[dict[str, Any]], episode_id: str
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    pending_main_obs = None
    pending_main_eid = None
    for e in events:
        et = e.get("event_type")
        payload = e.get("payload") or {}
        eid = e.get("event_id")
        if et == "main_input":
            pending_main_obs = payload.get("observation")
            pending_main_eid = eid
        elif et == "main_decision" and pending_main_obs is not None:
            user = (
                "Current planner observation (JSON):\n"
                + json.dumps(pending_main_obs, ensure_ascii=False, indent=2)
                + "\n\nOutput one JSON object only."
            )
            samples.append(
                _sample(
                    kind="main_sft",
                    messages=[
                        {"role": "system", "content": MAIN_SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    source_episode_id=episode_id,
                    source_event_id=str(eid),
                    extra={
                        "paired_input_event_id": pending_main_eid,
                        "path": "legacy",
                        "tag": "legacy_main",
                    },
                )
            )
            pending_main_obs = None
            pending_main_eid = None
    return samples


def _convert_sub_legacy(
    events: list[dict[str, Any]], episode_id: str
) -> list[dict[str, Any]]:
    """Old prompt-loop Sub (no Harness tools). Marked legacy."""
    samples: list[dict[str, Any]] = []
    for idx, e in enumerate(events):
        et = e.get("event_type")
        payload = e.get("payload") or {}
        eid = e.get("event_id")
        if et == "sub_search_decision":
            prev_obs = None
            prev_eid = None
            for pe in reversed(events[:idx]):
                if pe.get("event_type") == "sub_input" and pe.get("session_id") == e.get(
                    "session_id"
                ):
                    prev_obs = (pe.get("payload") or {}).get("observation")
                    prev_eid = pe.get("event_id")
                    break
            user = (
                "Sub observation (JSON):\n"
                + json.dumps(prev_obs or {}, ensure_ascii=False, indent=2)
                + "\n\nEmit SEARCH decision JSON."
            )
            samples.append(
                _sample(
                    kind="sub_query_sft",
                    messages=[
                        {"role": "system", "content": SUB_SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    source_episode_id=episode_id,
                    source_event_id=str(eid),
                    extra={
                        "paired_input_event_id": prev_eid,
                        "path": "legacy",
                        "tag": "legacy_sub",
                    },
                )
            )
        if et == "sub_report" and payload.get("via") != "submit_report_tool":
            prev_obs = None
            prev_eid = None
            for pe in reversed(events[:idx]):
                if pe.get("event_type") == "sub_input" and pe.get("session_id") == e.get(
                    "session_id"
                ):
                    prev_obs = (pe.get("payload") or {}).get("observation")
                    prev_eid = pe.get("event_id")
                    break
            user = (
                "Sub observation (JSON):\n"
                + json.dumps(prev_obs or {}, ensure_ascii=False, indent=2)
                + "\n\nEmit final REPORT JSON."
            )
            samples.append(
                _sample(
                    kind="sub_report_sft",
                    messages=[
                        {"role": "system", "content": SUB_SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    k: v
                                    for k, v in payload.items()
                                    if k
                                    not in {
                                        "via",
                                        "report_grounded",
                                        "report_has_substantive_conclusion",
                                    }
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    source_episode_id=episode_id,
                    source_event_id=str(eid),
                    extra={
                        "paired_input_event_id": prev_eid,
                        "path": "legacy",
                        "tag": "legacy_sub",
                    },
                )
            )
    return samples


def convert_raw_file(
    raw_path: str | Path,
    *,
    traj_dir: str | Path | None = None,
    require_submit_report: bool = True,
) -> list[dict[str, Any]]:
    raw_path = Path(raw_path)
    events = _load_events(raw_path)
    if not events:
        return []
    episode_id = str(events[0].get("episode_id") or raw_path.name.replace(".raw.jsonl", ""))
    parent = Path(traj_dir) if traj_dir is not None else raw_path.parent

    dsh_samples = _convert_from_dsh_sessions(
        parent,
        episode_id,
        require_submit_report=require_submit_report,
    )
    if dsh_samples:
        # If dsh Main missing, still add legacy main from raw for planner SFT.
        has_main = any(s["kind"] == "main_dsh_sft" for s in dsh_samples)
        if not has_main:
            dsh_samples.extend(_convert_main_legacy(events, episode_id))
        return dsh_samples

    # No zstd sessions → full legacy fallback
    samples = _convert_main_legacy(events, episode_id)
    samples.extend(_convert_sub_legacy(events, episode_id))
    return samples


def _summary_for_episode(traj_dir: Path, episode_id: str) -> dict[str, Any] | None:
    for p in traj_dir.glob("*.summary.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(s.get("episode_id")) == str(episode_id):
            return s
        raw = str(s.get("raw_path") or "")
        if episode_id and episode_id in raw:
            return s
    return None


def _summary_em(traj_dir: Path, episode_id: str) -> float | None:
    summary = _summary_for_episode(traj_dir, episode_id)
    if summary is None:
        return None
    m = summary.get("metrics") or {}
    return float(m.get("final_em") or 0.0)


def convert_dir(
    traj_dir: str | Path,
    out_path: str | Path,
    *,
    require_em: bool = False,
    require_submit_report: bool = True,
    min_n_search: int = 0,
    dsh_only: bool = False,
    kinds: set[str] | None = None,
) -> dict[str, Any]:
    traj_dir = Path(traj_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    path_counts: dict[str, int] = {}
    n = 0
    n_episodes = 0
    n_episodes_kept = 0
    with out_path.open("w", encoding="utf-8") as out:
        for raw in sorted(traj_dir.glob("*.raw.jsonl")):
            n_episodes += 1
            episode_id = raw.name.replace(".raw.jsonl", "")
            summary = _summary_for_episode(traj_dir, episode_id)
            metrics = (summary or {}).get("metrics") or {}
            if require_em:
                em = float(metrics.get("final_em") or 0.0)
                if em < 0.5:
                    continue
            if min_n_search > 0:
                if int(metrics.get("n_search") or 0) < min_n_search:
                    continue
            episode_samples: list[dict[str, Any]] = []
            for sample in convert_raw_file(
                raw,
                traj_dir=traj_dir,
                require_submit_report=require_submit_report,
            ):
                if dsh_only and sample.get("path") != "dsh_session":
                    continue
                if kinds is not None and sample.get("kind") not in kinds:
                    continue
                if require_em:
                    sample["final_em"] = 1.0
                if summary is not None:
                    sample["query_id"] = summary.get("query_id")
                    sample["episode_metrics"] = {
                        "n_search": int(metrics.get("n_search") or 0),
                        "final_em": float(metrics.get("final_em") or 0.0),
                        "failure_type": metrics.get("failure_type"),
                    }
                episode_samples.append(sample)
            if not episode_samples:
                continue
            n_episodes_kept += 1
            for sample in episode_samples:
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                counts[sample["kind"]] = counts.get(sample["kind"], 0) + 1
                path_counts[str(sample.get("path") or "?")] = (
                    path_counts.get(str(sample.get("path") or "?"), 0) + 1
                )
                n += 1
    return {
        "n_samples": n,
        "by_kind": counts,
        "by_path": path_counts,
        "out_path": str(out_path),
        "n_episodes": n_episodes,
        "n_episodes_kept": n_episodes_kept,
        "require_em": require_em,
        "require_submit_report": require_submit_report,
        "min_n_search": min_n_search,
        "dsh_only": dsh_only,
        "kinds": sorted(kinds) if kinds is not None else None,
        "converter_version": CONVERTER_VERSION,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "n_zstd_sessions_seen": sum(
            len(find_session_zstd(traj_dir, p.name.replace(".raw.jsonl", "")))
            for p in traj_dir.glob("*.raw.jsonl")
        ),
    }


# Re-export for tests / callers.
__all__ = [
    "convert_dir",
    "convert_raw_file",
]
