"""Tests for dsh-native SFT conversion."""

from __future__ import annotations

import json
from pathlib import Path

from native_ma.convert_sft import convert_dir, convert_raw_file
from native_ma.dsh_session_parse import find_session_zstd, parse_session_zstd


def test_parse_real_sub_session_has_search_and_submit():
    traj = Path("trajectories/native_ma/pilot_v14_sub_retry")
    if not traj.is_dir():
        return
    # Any EM episode
    ep = None
    for p in traj.glob("*.summary.json"):
        s = json.loads(p.read_text())
        if float((s.get("metrics") or {}).get("final_em") or 0) >= 0.5:
            ep = s["episode_id"]
            break
    if not ep:
        return
    paths = find_session_zstd(traj, ep, role="sub")
    assert paths, f"no sub zstd for {ep}"
    tr = parse_session_zstd(paths[0])
    assert tr is not None
    assert tr.n_search >= 1
    assert any(
        isinstance(b, dict) and b.get("type") == "tool-call" and b.get("name") == "search"
        for m in tr.messages
        if m.get("role") == "assistant"
        for b in (m.get("content") or [])
    )


def test_convert_v14_dsh_no_xml_tool_call(tmp_path: Path):
    traj = Path("trajectories/native_ma/pilot_v14_sub_retry")
    if not traj.is_dir() or not list(traj.glob("*.raw.jsonl")):
        return
    out = tmp_path / "derived.jsonl"
    stats = convert_dir(traj, out, require_em=False, require_submit_report=True)
    assert stats["n_samples"] > 0
    assert stats["by_kind"].get("sub_dsh_sft", 0) > 0
    assert stats["by_kind"].get("sub_harness_sft", 0) == 0
    assert stats["by_path"].get("dsh_session", 0) > 0

    blob = out.read_text()
    rows = [json.loads(l) for l in blob.splitlines()]
    sub = next(r for r in rows if r["kind"] == "sub_dsh_sft")
    assert sub["path"] == "dsh_session"
    asst = [m for m in sub["messages"] if m["role"] == "assistant"]
    assert asst
    # Primary format is dsh content blocks — not a bare BC XML assistant string.
    assert isinstance(asst[0]["content"], list)
    assert not any(
        isinstance(m.get("content"), str) and m["content"].strip().startswith("<tool_call>")
        for m in asst
    )
    assert any(
        isinstance(b, dict) and b.get("type") == "tool-call" and b.get("name") == "search"
        for m in asst
        for b in m["content"]
        if isinstance(m.get("content"), list)
    )
    assert any(
        isinstance(b, dict)
        and b.get("type") == "tool-call"
        and b.get("name") == "submit_report"
        for m in asst
        for b in m["content"]
        if isinstance(m.get("content"), list)
    )


def test_convert_em_filter(tmp_path: Path):
    traj = Path("trajectories/native_ma/pilot_v14_sub_retry")
    if not traj.is_dir():
        return
    out = tmp_path / "em.jsonl"
    stats = convert_dir(traj, out, require_em=True, require_submit_report=True)
    assert stats["n_episodes_kept"] == 2
    assert stats["by_kind"].get("sub_dsh_sft", 0) >= 1


def test_train_bc_flatten_blocks():
    from bc.train_bc import _assistant_blocks_to_openai, _messages_have_dsh_blocks

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "thinking"},
                {
                    "type": "tool-call",
                    "id": "c1",
                    "name": "search",
                    "arguments": '{"query":"q"}',
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "{}"},
    ]
    assert _messages_have_dsh_blocks(msgs)
    flat = _assistant_blocks_to_openai(msgs)
    asst = flat[2]
    assert asst["role"] == "assistant"
    assert asst.get("tool_calls")
    assert asst["tool_calls"][0]["function"]["name"] == "search"
    assert flat[3]["role"] == "tool"
