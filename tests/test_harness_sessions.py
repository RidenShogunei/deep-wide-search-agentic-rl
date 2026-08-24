"""Harness session helpers (think stripping, history policy)."""

from __future__ import annotations

from native_ma.harness_sessions import AgentSession


def test_visible_assistant_text_strips_think_keeps_json():
    raw = (
        "<think>long reasoning</think>\n"
        '{"next_action":"SEARCH","query":"foo bar"}'
    )
    visible = AgentSession._visible_assistant_text(raw)
    assert "redacted_thinking" not in visible
    assert '"next_action":"SEARCH"' in visible

def test_needs_json_retry_think_only():
    raw = "<think>only reasoning</think>"
    visible = AgentSession._visible_assistant_text(raw)
    assert AgentSession._needs_json_retry(raw, visible)


def test_needs_json_retry_false_when_json_present():
    raw = '<think>x</think>\n{"next_action":"SEARCH"}'
    visible = AgentSession._visible_assistant_text(raw)
    assert not AgentSession._needs_json_retry(raw, visible)


def test_visible_assistant_text_think_only_returns_empty():
    raw = "<think>only reasoning with no json tail"
    assert AgentSession._visible_assistant_text(raw) == ""


def test_reset_conversation_bumps_harness_epoch(tmp_path):
    sess = AgentSession(
        "main",
        system_prompt="sys",
        session_root=tmp_path,
        prefer_harness=False,
        persistent_harness=True,
    )
    assert sess._harness_session_id() == sess.session_id
    sid1 = sess.reset_conversation(reason="test")
    assert sid1 == f"{sess.session_id}--r1"
    assert sess._harness_session_id() == sid1
    assert len(sess.messages) == 1
    assert sess.messages[0]["role"] == "system"
