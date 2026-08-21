"""Unit tests for native_ma protocol parsing (no API / BM25)."""

from __future__ import annotations

from native_ma.protocol import (
    looks_like_report,
    parse_main_action_native,
    parse_sub_report_native,
    parse_sub_search_decision,
)


def test_parse_main_spawn():
    text = '{"act_type":"SPAWN","subgoal":"find the year","budget":{"max_search_calls":3}}'
    act = parse_main_action_native(text)
    assert act.act_type == "SPAWN"
    assert act.subgoal == "find the year"
    assert act.budget.max_search_calls == 3


def test_parse_main_answer_with_think():
    text = "<think>reason</think>\n\n{\"act_type\":\"ANSWER\",\"answer\":\"42\"}"
    act = parse_main_action_native(text)
    assert act.act_type == "ANSWER"
    assert act.answer == "42"


def test_parse_search_and_report():
    d = parse_sub_search_decision(
        '{"known_facts":["a"],"information_gap":"g","search_intent":"i","query":"q","next_action":"SEARCH"}'
    )
    assert d is not None
    assert d.query == "q"
    assert d.next_action == "SEARCH"
    rtext = (
        '{"subgoal":"g","status":"SUPPORTED","answer_or_finding":"x",'
        '"evidence":[{"doc_id":"1","quote_or_snippet":"snip","source_rank":0}],'
        '"claims":["x"],"sources":["1"]}'
    )
    assert looks_like_report(rtext)
    rep = parse_sub_report_native(rtext)
    assert rep.status == "SUPPORTED"
    assert rep.sources == ["1"]
    leg = rep.to_legacy_dict()
    assert "claims" in leg and "sources" in leg
