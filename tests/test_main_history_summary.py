"""Main observation history_summary vs full reports partitioning."""

from __future__ import annotations

from native_ma.protocol import (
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


def test_partition_latest_full_older_summarized():
    r1 = _entry(subgoal="hop1", finding="A")
    r2 = _entry(subgoal="hop2", finding="B")
    visible, history = partition_main_reports_for_observation([r1, r2])
    assert len(visible) == 1
    assert visible[0]["report"]["answer_or_finding"] == "B"
    assert len(history) == 1
    assert history[0]["answer_or_finding"] == "A"
    assert history[0]["subgoal"] == "hop1"


def test_partition_include_all_full_for_force_answer():
    r1 = _entry(subgoal="hop1", finding="A")
    r2 = _entry(subgoal="hop2", finding="B")
    visible, history = partition_main_reports_for_observation(
        [r1, r2], include_all_full=True
    )
    assert len(visible) == 2
    assert history == []


def test_main_observation_payload_auto_partitions():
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
    assert len(obs["reports"]) == 1
    assert obs["reports"][0]["report"]["answer_or_finding"] == "B"
    assert len(obs["history_summary"]) == 1
    assert obs["history_summary"][0]["answer_or_finding"] == "A"


def test_main_observation_payload_force_answer_keeps_all_full():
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
