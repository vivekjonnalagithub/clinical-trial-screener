"""Tests for the Writer (Summarizer) and the Critic.

Offline tests use hand-written details/drafts and fake AI replies.
The live test runs the real AI on sample question 1:
    python -m pytest -v -m live tests/test_summarizer_critic.py
"""
import pytest

from screener.critic import AIReview, CriticIssue, code_checks, review
from screener.eligibility import screen_records
from screener.evidence import number_in_quote
from screener.llm import LLMUnavailableError
from screener.models import Record
from screener.rag import load_synthetic_records
from screener.summarizer import (
    EvidenceRow,
    QuotedNumber,
    QuotedText,
    StudyDetails,
    Synthesis,
    build_evidence_table,
    verify_details,
    write_synthesis,
)

RECORD = Record(
    record_id="SYN001", source_type="synthetic", title="Metformin trial", publication_year=2019,
    abstract="Participants were randomized to metformin (120 participants) or placebo (120 participants). "
             "The composite outcome occurred in 12 participants receiving metformin and 20 receiving placebo.",
)

ROWS = [
    EvidenceRow(record_id="SYN001", source_type="synthetic", title="t", year=2019, total_participants=240,
                comparator="placebo", outcome="CV death, MI or stroke", follow_up="18 months",
                metformin_events="12/120 (10.0%)", comparator_events="20/120 (16.7%)"),
    EvidenceRow(record_id="SYN002", source_type="synthetic", title="t", year=2022, total_participants=320,
                comparator="placebo", outcome="CV death, MI or stroke", follow_up="18 months",
                metformin_events="24/160 (15.0%)", comparator_events="16/160 (10.0%)"),
]
PUBMED_ROWS = [EvidenceRow(record_id="PMID:111", source_type="pubmed", title="t", year=2024)]


def no_ai(*args, **kwargs):
    raise AssertionError("AI should not be called")


def fake_ai(issues):
    return lambda system, prompt, schema: AIReview(issues=issues)


# --- Shared number check -------------------------------------------------------
@pytest.mark.parametrize("value, quote, ok", [
    (6, "Six events occurred with metformin", True),
    (80, "with 80 randomized to each arm", True),
    (1234, "n = 1,234 adults", True),
    (12, "120 participants", False),  # 12 is not 120
])
def test_number_in_quote(value, quote, ok):
    assert number_in_quote(value, quote) is ok


# --- Writer, Step B: verify details + build table --------------------------------
def test_invented_numbers_are_dropped():
    details = StudyDetails(
        comparator=QuotedText(value="placebo", quote="or placebo (120 participants)"),
        metformin_group_size=QuotedNumber(value=120, quote="metformin (120 participants)"),
        comparator_group_size=QuotedNumber(value=120, quote="placebo (120 participants)"),
        primary_outcome=QuotedText(value="composite", quote="The composite outcome occurred"),
        follow_up=QuotedText(value="24 months", quote="followed for 24 months"),  # invented
        metformin_group_events=QuotedNumber(value=12, quote="occurred in 12 participants receiving metformin"),
        comparator_group_events=QuotedNumber(value=25, quote="20 receiving placebo"),  # wrong number
        effect_estimate=QuotedText(), stated_gaps=QuotedText(),
    )
    checked, warnings = verify_details(details, RECORD)
    assert checked.follow_up.value == ""
    assert checked.comparator_group_events.value is None
    assert checked.metformin_group_events.value == 12
    assert len(warnings) == 2


def test_table_only_has_included_studies_and_code_calculates_rates():
    records = load_synthetic_records()

    class D:  # minimal stand-in for an EligibilityDecision
        def __init__(self, rid, decision):
            self.record_id, self.decision, self.facts = rid, decision, None

    decisions = [D("SYN001", "include"), D("SYN005", "exclude")]
    details = StudyDetails(
        comparator=QuotedText(), metformin_group_size=QuotedNumber(value=120, quote="metformin (120 participants)"),
        comparator_group_size=QuotedNumber(), primary_outcome=QuotedText(), follow_up=QuotedText(),
        metformin_group_events=QuotedNumber(value=12, quote="occurred in 12 participants receiving metformin"),
        comparator_group_events=QuotedNumber(), effect_estimate=QuotedText(), stated_gaps=QuotedText(),
    )
    rows = build_evidence_table(records, decisions, extractor=lambda r: details)
    assert [r.record_id for r in rows] == ["SYN001"]
    assert rows[0].metformin_events == "12/120 (10.0%)"
    assert rows[0].comparator_events == "not reported"
    assert rows[0].effect_estimate == "not reported"


def test_extraction_failure_keeps_row_with_warning():
    class D:
        record_id, decision, facts = "SYN001", "include", None

    def broken(record):
        raise LLMUnavailableError("busy")

    rows = build_evidence_table(load_synthetic_records(), [D()], extractor=broken)
    assert rows[0].metformin_events == "not reported" and "could not be extracted" in rows[0].warnings[0]


def test_no_included_studies_means_no_ai_call():
    s = write_synthesis("q", [], [], llm=no_ai)
    assert s.synthetic_summary == "" and s.pubmed_summary == "" and s.limitations


# --- Critic, layer 1: code checks ------------------------------------------------
GOOD = Synthesis(
    synthetic_summary="Findings are mixed. In one trial, 12/120 on metformin had events versus 20/120 on "
                      "placebo [SYN001]. In another, 24/160 versus 16/160 [SYN002].",
    pubmed_summary="", limitations=["No confidence intervals reported."],
)


def test_good_draft_passes_code_checks():
    assert code_checks(GOOD, ROWS, PUBMED_ROWS) == []


def test_bad_draft_is_caught():
    # The classic weak draft: overconfident AND citing an excluded study.
    bad = Synthesis(synthetic_summary="Metformin proves heart benefit [SYN004].", pubmed_summary="", limitations=[])
    issues = code_checks(bad, ROWS, PUBMED_ROWS)
    assert any(i.category == "citation" and "SYN004" in i.problem for i in issues)


def test_invented_number_is_caught():
    bad = Synthesis(synthetic_summary="Events fell by 40% with metformin [SYN001].", pubmed_summary="", limitations=[])
    assert any(i.category == "number" and "40" in i.problem for i in code_checks(bad, ROWS, PUBMED_ROWS))


def test_number_without_citation_is_caught():
    bad = Synthesis(synthetic_summary="12/120 had events on metformin.", pubmed_summary="", limitations=[])
    assert any("no citation" in i.problem for i in code_checks(bad, ROWS, PUBMED_ROWS))


def test_mixing_synthetic_and_pubmed_is_caught():
    bad = Synthesis(synthetic_summary="Results were mixed [SYN001] [PMID:111].", pubmed_summary="", limitations=[])
    assert any(i.category == "mixing_sources" for i in code_checks(bad, ROWS, PUBMED_ROWS))


def test_several_ids_in_one_bracket_are_understood():
    # Found in a live run: "[PMID:1, PMID:2]" was wrongly reported as "no citation".
    ok = Synthesis(synthetic_summary="Findings are mixed in 2 trials [SYN001, SYN002].",
                   pubmed_summary="", limitations=[])
    assert code_checks(ok, ROWS, PUBMED_ROWS) == []


def test_excluded_id_inside_multi_id_bracket_is_still_caught():
    bad = Synthesis(synthetic_summary="Results were mixed [SYN001, SYN004].", pubmed_summary="", limitations=[])
    assert any("SYN004" in i.problem for i in code_checks(bad, ROWS, PUBMED_ROWS))


# --- Critic verdicts --------------------------------------------------------------
def test_major_ai_issue_means_revise():
    overclaim = CriticIssue(severity="major", category="overclaim",
                            problem='"clearly reduces" is not supported', fix="Say findings are mixed.")
    r = review("q", GOOD, ROWS, PUBMED_ROWS, llm=fake_ai([overclaim]))
    assert r.verdict == "revise" and r.major_issues == [overclaim]


def test_minor_issue_only_means_approve():
    minor = CriticIssue(severity="minor", category="other", problem="wording", fix="simplify")
    assert review("q", GOOD, ROWS, PUBMED_ROWS, llm=fake_ai([minor])).verdict == "approve"


def test_ai_review_failure_is_disclosed_not_crash():
    def broken(*a):
        raise LLMUnavailableError("busy")

    r = review("q", GOOD, ROWS, PUBMED_ROWS, llm=broken)
    assert r.verdict == "approve" and r.ai_review_completed is False


# --- Live: sample question 1 -----------------------------------------------------
@pytest.mark.live
def test_live_question_1_mixed_findings():
    records = load_synthetic_records()
    decisions = screen_records(records)
    rows = build_evidence_table(records, decisions)
    events = {r.record_id: (r.metformin_events, r.comparator_events) for r in rows}
    assert events == {
        "SYN001": ("12/120 (10.0%)", "20/120 (16.7%)"),
        "SYN002": ("24/160 (15.0%)", "16/160 (10.0%)"),
        "SYN008": ("6/80 (7.5%)", "7/80 (8.8%)"),
    }
    question = "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"
    synthesis = write_synthesis(question, rows, [])
    text = synthesis.synthetic_summary.lower()
    assert all(f"[{rid}]" in synthesis.synthetic_summary for rid in events)
    assert "mixed" in text
    assert "proves" not in text and "proven" not in text
    assert code_checks(synthesis, rows, []) == []
