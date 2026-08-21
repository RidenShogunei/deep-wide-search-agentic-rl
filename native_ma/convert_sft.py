"""Deterministic converter: raw trajectories → derived SFT JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from native_ma import CONVERTER_VERSION, PROMPT_SCHEMA_VERSION, SCHEMA_VERSION
from native_ma.protocol import MAIN_SYSTEM_PROMPT, SUB_SYSTEM_PROMPT


def _sample(
    *,
    kind: str,
    messages: list[dict[str, str]],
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


def convert_raw_file(raw_path: str | Path) -> list[dict[str, Any]]:
    raw_path = Path(raw_path)
    events: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    if not events:
        return []
    episode_id = events[0]["episode_id"]
    samples: list[dict[str, Any]] = []

    # Pair main_input → main_decision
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
                    extra={"paired_input_event_id": pending_main_eid},
                )
            )
            pending_main_obs = None
            pending_main_eid = None

        if et == "sub_search_decision":
            # Find preceding sub_input
            prev_obs = None
            prev_eid = None
            for pe in reversed(events[: events.index(e)]):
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
                    extra={"paired_input_event_id": prev_eid},
                )
            )
            if payload.get("result_assessment"):
                ra = payload["result_assessment"]
                # Skip placeholder assessments from enforcement fallback.
                if (
                    isinstance(ra, dict)
                    and ra.get("remaining_gap") == "model_omitted_assessment"
                ):
                    continue
                samples.append(
                    _sample(
                        kind="sub_evidence_assessment_sft",
                        messages=[
                            {"role": "system", "content": SUB_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    "Given the latest tool results and state, "
                                    "emit assessment fields in a SEARCH/REPORT JSON."
                                ),
                            },
                            {
                                "role": "assistant",
                                "content": json.dumps(payload, ensure_ascii=False),
                            },
                        ],
                        source_episode_id=episode_id,
                        source_event_id=str(eid),
                    )
                )

        if et == "sub_report":
            prev_obs = None
            prev_eid = None
            for pe in reversed(events[: events.index(e)]):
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
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                    source_episode_id=episode_id,
                    source_event_id=str(eid),
                    extra={"paired_input_event_id": prev_eid},
                )
            )
    return samples


def convert_dir(
    traj_dir: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    traj_dir = Path(traj_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    n = 0
    with out_path.open("w", encoding="utf-8") as out:
        for raw in sorted(traj_dir.glob("*.raw.jsonl")):
            for sample in convert_raw_file(raw):
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                counts[sample["kind"]] = counts.get(sample["kind"], 0) + 1
                n += 1
    return {"n_samples": n, "by_kind": counts, "out_path": str(out_path)}
