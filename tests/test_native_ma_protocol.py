"""Unit tests for native_ma protocol parsing and outcome classification."""

from __future__ import annotations

from native_ma.metrics import classify_episode_outcome, reclassify_summary
from native_ma.protocol import (
    looks_like_report,
    parse_main_action_native,
    parse_sub_report_native,
    parse_sub_search_decision,
    is_good_main_answer_span,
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


def test_parse_main_answer_exact_answer_bc_plus():
    text = (
        '```json\n{"action":"ANSWER","exact_answer":"February 9, 2021",'
        '"supporting_evidence":"..."}\n```'
    )
    act = parse_main_action_native(text)
    assert act.act_type == "ANSWER"
    assert act.answer == "February 9, 2021"


def test_is_good_main_answer_span_rejects_prose():
    assert is_good_main_answer_span("Mountain View")
    assert not is_good_main_answer_span(
        "revenue in excess of US$46 billion in its fiscal year 2022"
    )
    assert not is_good_main_answer_span("")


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


def test_classify_clean_success():
    ft, flags = classify_episode_outcome(
        final_answer="Paris",
        answered_by_main_action=True,
        n_search=2,
        reports=[{"report": {"status": "SUPPORTED", "answer_or_finding": "Paris"}}],
        is_correct=True,
        n_sub_sessions=1,
    )
    assert ft is None
    assert "no_search" not in flags


def test_classify_answered_without_search():
    ft, flags = classify_episode_outcome(
        final_answer="Paris",
        answered_by_main_action=True,
        n_search=0,
        reports=[],
        is_correct=True,
        n_sub_sessions=0,
    )
    assert ft == "answered_without_search"
    assert "no_search" in flags


def test_classify_wrong_answer():
    ft, _flags = classify_episode_outcome(
        final_answer="London",
        answered_by_main_action=True,
        n_search=3,
        reports=[{"report": {"status": "PARTIAL", "answer_or_finding": "London"}}],
        is_correct=False,
        n_sub_sessions=1,
    )
    assert ft == "wrong_answer"


def test_classify_fallback_correct_is_not_hard_fail():
    ft, flags = classify_episode_outcome(
        final_answer="Paris",
        answered_by_main_action=False,
        n_search=2,
        reports=[{"report": {"status": "SUPPORTED", "answer_or_finding": "Paris"}}],
        is_correct=True,
        n_sub_sessions=1,
    )
    assert ft is None
    assert "main_fallback_answer" in flags


def test_reclassify_summary_sticky_main_no_answer():
    summary = {
        "episode_id": "x",
        "reports": [{"report": {"status": "SUPPORTED", "answer_or_finding": "A"}}],
        "metrics": {
            "final_em": 1.0,
            "final_answer": "A",
            "n_search": 2,
            "n_sub_sessions": 1,
            "failure_type": "main_no_answer",
        },
    }
    out = reclassify_summary(summary)
    assert out["metrics"]["failure_type"] is None
    assert "main_fallback_answer" in (out["metrics"].get("quality_flags") or [])
