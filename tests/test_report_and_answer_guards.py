"""Sub report grounding and Main answer guards."""

from __future__ import annotations

from native_ma.protocol import (
    EvidenceItem,
    SubReportNative,
    looks_like_invalid_main_answer,
    looks_like_uncertainty_prose,
    main_observation_report_entry,
    quote_supported_by_snippets,
    report_has_substantive_conclusion,
    report_is_grounded_for_main,
    report_is_usable_for_main,
    reports_have_substantive_conclusion,
    sanitize_report_against_snippets,
)


def test_uncertainty_prose_detected():
    assert looks_like_uncertainty_prose("After exhausting 5 searches, could not identify")
    assert not looks_like_uncertainty_prose("Mountain View")


def test_long_main_answer_invalid():
    assert looks_like_invalid_main_answer("x" * 130)


def test_quote_must_appear_in_snippets():
    blob = "The snake was nicknamed Psycho Sally in the article."
    assert quote_supported_by_snippets("nicknamed Psycho Sally", blob)
    assert not quote_supported_by_snippets("made up quote here", blob)


def test_usable_report_requires_snippet_evidence():
    ok = SubReportNative(
        subgoal="g",
        status="SUPPORTED",
        answer_or_finding="Psycho Sally",
        claims=["Nickname is Psycho Sally"],
        evidence=[
            EvidenceItem(
                doc_id="42",
                quote_or_snippet="nicknamed Psycho Sally in the piece",
            )
        ],
        sources=["42"],
    )
    blob = "She nicknamed Psycho Sally in the piece about black mambas."
    ok = sanitize_report_against_snippets(ok, blob)
    assert report_is_usable_for_main(ok)

    weak = SubReportNative(
        subgoal="g",
        status="PARTIAL",
        answer_or_finding="Unable to verify the nickname",
        claims=["couple catches black mambas"],
        evidence=[EvidenceItem(doc_id="1", quote_or_snippet="invented quote xyz")],
    )
    weak = sanitize_report_against_snippets(weak, blob)
    assert report_is_usable_for_main(weak)
    assert not report_is_grounded_for_main(weak, blob)


def test_claims_only_partial_report_usable():
    partial = SubReportNative(
        subgoal="g",
        status="PARTIAL",
        claims=["Simon Keys catches black mambas in Durban"],
        evidence=[],
    )
    assert report_is_usable_for_main(partial)
    entry = main_observation_report_entry(
        partial, from_sub_session="sub-1", subgoal="find nickname"
    )
    assert "suppressed_weak_report" not in entry
    assert entry["report"]["claims"]


def test_hedging_only_report_suppressed_for_main():
    weak = SubReportNative(
        subgoal="g",
        status="PARTIAL",
        answer_or_finding="unknown",
        evidence=[],
    )
    entry = main_observation_report_entry(
        weak, from_sub_session="sub-1", subgoal="find nickname"
    )
    assert entry.get("suppressed_weak_report") is True
    assert entry["report"]["claims"] == []


def test_evidence_only_report_not_usable():
    """Evidence quotes without finding/claims must not pass to Main."""
    ev_only = SubReportNative(
        subgoal="g",
        status="PARTIAL",
        evidence=[
            EvidenceItem(
                doc_id="20839",
                quote_or_snippet="The deadliest and fastest snake in Africa! The death kisser.",
            )
        ],
        sources=["20839"],
    )
    assert not report_has_substantive_conclusion(ev_only)
    assert not report_is_usable_for_main(ev_only)
    entry = main_observation_report_entry(
        ev_only, from_sub_session="sub-1", subgoal="find nickname"
    )
    assert entry.get("suppressed_weak_report") is True


def test_reports_have_substantive_conclusion():
    weak = {
        "report": {
            "status": "PARTIAL",
            "answer_or_finding": "",
            "claims": [],
            "evidence": [{"doc_id": "1", "quote_or_snippet": "some quote"}],
        }
    }
    strong = {
        "report": {
            "status": "SUPPORTED",
            "answer_or_finding": "Psycho Sally",
            "claims": ["Nickname is Psycho Sally"],
            "evidence": [],
        }
    }
    assert not reports_have_substantive_conclusion([weak])
    assert reports_have_substantive_conclusion([weak, strong])
    assert not reports_have_substantive_conclusion(
        [{"suppressed_weak_report": True, "report": strong["report"]}]
    )
