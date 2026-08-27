"""Main observation history_summary vs full reports partitioning."""

from __future__ import annotations

import json

from native_ma.protocol import (
    MAIN_OBS_FULL_REPORTS_MAX_CHARS,
    main_observation_payload,
    partition_main_reports_for_observation,
    summarize_report_entry_for_history,
)


def _entry(
    *,
    subgoal: str,
    finding: str = "",
    claims: list[str] | None = None,
    evidence_quote: str = "long evidence quote that should not appear in summary",
    suppressed: bool = False,
) -> dict:
    payload = {
        "subgoal": subgoal,
        "from_sub_session": "sub-1",
        "report": {
            "subgoal": subgoal,
            "status": "SUPPORTED",
            "answer_or_finding": finding,
            "claims": claims or [],
            "evidence": [{"doc_id": "1", "quote_or_snippet": evidence_quote}],
            "sources": ["1"],
        },
    }
    if suppressed:
        payload["suppressed_weak_report"] = True
    return payload


def test_summarize_omits_evidence_quotes():
    entry = _entry(subgoal="find city", finding="Mountain View", claims=["HQ in Mountain View"])
    summary = summarize_report_entry_for_history(entry, round_id=0)
    assert summary["answer_or_finding"] == "Mountain View"
    assert summary["claims"] == ["HQ in Mountain View"]
    assert "evidence" not in summary
    assert summary["round"] == 0


def test_partition_keeps_small_reports_all_full():
    """Under budget: no compression (threshold policy)."""
    r1 = _entry(subgoal="hop1", finding="A")
    r2 = _entry(subgoal="hop2", finding="B")
    visible, history = partition_main_reports_for_observation([r1, r2])
    assert len(visible) == 2
    assert history == []
    assert visible[0]["report"]["answer_or_finding"] == "A"
    assert visible[1]["report"]["answer_or_finding"] == "B"


def test_partition_compresses_oldest_when_over_budget():
    fat_quote = "x" * (MAIN_OBS_FULL_REPORTS_MAX_CHARS // 2 + 200)
    r1 = _entry(subgoal="hop1", finding="A", evidence_quote=fat_quote)
    r2 = _entry(subgoal="hop2", finding="B", evidence_quote=fat_quote)
    r3 = _entry(subgoal="hop3", finding="C", evidence_quote=fat_quote)
    assert len(json.dumps([r1, r2, r3], ensure_ascii=False)) > MAIN_OBS_FULL_REPORTS_MAX_CHARS
    visible, history = partition_main_reports_for_observation([r1, r2, r3])
    assert history, "expected oldest reports to be summarized"
    assert history[0]["answer_or_finding"] == "A"
    assert "evidence" not in history[0]
    assert visible
    assert visible[-1]["report"]["answer_or_finding"] == "C"
    assert len(json.dumps(visible, ensure_ascii=False)) <= MAIN_OBS_FULL_REPORTS_MAX_CHARS or len(
        visible
    ) == 1


def test_partition_include_all_full_when_under_budget():
    r1 = _entry(subgoal="hop1", finding="A")
    r2 = _entry(subgoal="hop2", finding="B")
    visible, history = partition_main_reports_for_observation(
        [r1, r2], include_all_full=True
    )
    assert len(visible) == 2
    assert history == []


def test_main_observation_payload_under_budget_keeps_all_full():
    reports = [
        _entry(subgoal="hop1", finding="A"),
        _entry(subgoal="hop2", finding="B"),
    ]
    obs = main_observation_payload(
        question="q",
        reports=reports,
        budget=4,
        round_id=2,
    )
    assert len(obs["reports"]) == 2
    assert obs["history_summary"] == []


def test_main_observation_payload_force_answer_keeps_all_full_when_small():
    reports = [
        _entry(subgoal="hop1", finding="A"),
        _entry(subgoal="hop2", finding="B"),
    ]
    obs = main_observation_payload(
        question="q",
        reports=reports,
        budget=0,
        round_id=2,
        include_all_full=True,
    )
    assert len(obs["reports"]) == 2
    assert obs["history_summary"] == []
