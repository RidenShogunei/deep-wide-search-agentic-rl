"""Guards and parsers for JSON-shaped Main outputs."""

from __future__ import annotations

from native_ma.protocol import (
    extract_subgoal_from_json_blob,
    fallback_main_subgoal,
    looks_like_invalid_main_answer,
    looks_like_json_subgoal,
    parse_main_action_native,
    sub_observation_payload,
)


def test_looks_like_json_subgoal_detects_partial_json():
    assert looks_like_json_subgoal('{"known_facts":[],"information_gap":"foo"}')


def test_looks_like_json_subgoal_plain_text_false():
    assert not looks_like_json_subgoal("Find the company founded after 2002")


def test_extract_subgoal_from_json_blob():
    blob = (
        '{"act_type":"SPAWN","subgoal":"Identify the beach concert host company",'
        '"budget":{"max_search_calls":4}}'
    )
    assert extract_subgoal_from_json_blob(blob) == "Identify the beach concert host company"


def test_parse_main_sub_goal_alias():
    text = '{"action":"SPAWN","sub_goal":"Find the snake nickname"}'
    act = parse_main_action_native(text)
    assert act.act_type == "SPAWN"
    assert act.subgoal == "Find the snake nickname"


def test_parse_main_sub_json_not_answer():
    text = '{"known_facts":[],"information_gap":"foo","query":"bar","next_action":"SEARCH"}'
    act = parse_main_action_native(text)
    assert act.act_type == "SPAWN"
    assert act.subgoal == "foo"


def test_parse_main_invalid_json_not_answer():
    text = '{"known_facts":["x"],"query":"y","next_action":"REPORT"}'
    act = parse_main_action_native(text)
    assert act.act_type == "SPAWN"


def test_looks_like_invalid_main_answer_json():
    assert looks_like_invalid_main_answer('{"known_facts":[],"query":"x"}')


def test_looks_like_invalid_main_answer_short_span_ok():
    assert not looks_like_invalid_main_answer("Mountain View")


def test_fallback_main_subgoal_from_question():
    sg = fallback_main_subgoal(
        "Which city hosted the beach concert in 2019?",
        {},
        raw_text='{"action":"SPAWN","sub_goal":""}',
    )
    assert "beach concert" in sg or "corpus evidence" in sg


def test_sub_observation_hides_question_by_default():
    obs = sub_observation_payload(
        subgoal="Find the nickname in a late-2010s article",
        question="This animal is the deadliest in Africa...",
        tool_budget=4,
    )
    assert "question" not in obs
    assert obs["subgoal"]


def test_sub_observation_can_opt_in_question():
    obs = sub_observation_payload(
        subgoal="g",
        question="full q",
        tool_budget=1,
        share_question=True,
    )
    assert obs["question"] == "full q"
