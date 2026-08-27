"""Deterministic converter: dsh sessions → derived SFT JSONL.

Parses DeepSeek Harness ``session.jsonl.zstd`` into ``sub_dsh_sft`` /
``main_dsh_sft`` with native content blocks (text + tool-call).
Episodes without zstd sessions are skipped.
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
from native_ma.protocol import MAIN_SYSTEM_PROMPT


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
            messages = _build_dsh_messages(
                system=tr.system,
                session_messages=tr.messages,
                fallback_system=MAIN_SYSTEM_PROMPT,
            )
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


def convert_raw_file(
    raw_path: str | Path,
    *,
    traj_dir: str | Path | None = None,
    require_submit_report: bool = True,
) -> list[dict[str, Any]]:
    raw_path = Path(raw_path)
    episode_id = raw_path.name.replace(".raw.jsonl", "")
    parent = Path(traj_dir) if traj_dir is not None else raw_path.parent
    return _convert_from_dsh_sessions(
        parent,
        episode_id,
        require_submit_report=require_submit_report,
    )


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


__all__ = [
    "convert_dir",
    "convert_raw_file",
]
