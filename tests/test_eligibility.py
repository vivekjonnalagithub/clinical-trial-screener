"""Tests for the Eligibility agent.

Offline tests feed hand-written facts into the rule code (no AI, free, instant).
The live test runs the real AI on all 8 synthetic studies:
    python -m pytest -v -m live
"""
import pytest

from screener.eligibility import (
    ExtractedFacts,
    Fact,
    SampleSize,
    screen_record,
    screen_records,
)
from screener.llm import LLMUnavailableError
from screener.models import Record
from screener.rag import load_synthetic_records

ABSTRACT = (
    "This randomized placebo-controlled trial enrolled 240 adults with type 2 diabetes. "
    "Participants received metformin or placebo. The primary outcome was cardiovascular death, "
    "myocardial infarction or stroke."
)


def make_record(year=2019, abstract=ABSTRACT):
    return Record(record_id="T1", source_type="synthetic", title="Metformin trial",
                  abstract=abstract, publication_year=year)


def make_facts(**changes):
    """Facts for a study that passes every rule; override pieces per test."""
    facts = dict(
        human_participants=Fact(answer="yes", quote="enrolled 240 adults"),
        randomised=Fact(answer="yes", quote="This randomized placebo-controlled trial"),
        total_sample_size=SampleSize(value=240, quote="enrolled 240 adults"),
        population_adults_type2_diabetes=Fact(answer="yes", quote="adults with type 2 diabetes"),
        metformin_is_tested_treatment=Fact(answer="yes", quote="received metformin or placebo"),
        cardiovascular_outcome=Fact(answer="yes", quote="cardiovascular death, myocardial infarction or stroke"),
    )
    facts.update(changes)
    return ExtractedFacts(**facts)


def screen(facts, record=None):
    return screen_record(record or make_record(), extractor=lambda r: facts)


# --- Include ----------------------------------------------------------------
def test_all_rules_pass_is_include():
    d = screen(make_facts())
    assert d.decision == "include" and d.reasons == []
    assert all(c.status == "pass" for c in d.checks)


# --- Sample size boundary (the SYN006 trap) ----------------------------------
@pytest.mark.parametrize("n, expected", [(50, "exclude"), (51, "include"), (12, "exclude")])
def test_sample_size_must_be_more_than_50(n, expected):
    abstract = ABSTRACT.replace("240", str(n))
    facts = make_facts(total_sample_size=SampleSize(value=n, quote=f"enrolled {n} adults"),
                       human_participants=Fact(answer="yes", quote=f"enrolled {n} adults"))
    d = screen(facts, make_record(abstract=abstract))
    assert d.decision == expected
    if expected == "exclude":
        assert "50 or fewer" in d.reasons[0]


def test_missing_sample_size_is_needs_review():
    d = screen(make_facts(total_sample_size=SampleSize()))
    assert d.decision == "needs_review"
    assert d.reasons == ["sample size > 50: total sample size not reported"]


# --- Each exclusion rule names itself ----------------------------------------
def test_animal_study_is_excluded():
    d = screen(make_facts(human_participants=Fact(answer="no", quote="enrolled 240 adults")))
    assert d.decision == "exclude" and "animal" in d.reasons[0]


def test_non_randomised_is_excluded():
    d = screen(make_facts(randomised=Fact(answer="no", quote="This randomized placebo-controlled trial")))
    assert d.decision == "exclude" and "non-randomised" in d.reasons[0]


@pytest.mark.parametrize("year, expected", [(2014, "exclude"), (2015, "include"), (None, "needs_review")])
def test_publication_year_rule(year, expected):
    assert screen(make_facts(), make_record(year=year)).decision == expected


def test_out_of_scope_outcome_is_excluded():
    d = screen(make_facts(cardiovascular_outcome=Fact(answer="no", quote="The primary outcome was")))
    assert d.decision == "exclude" and "out of scope" in d.reasons[0]


def test_definite_exclusion_beats_missing_detail():
    # Fails a rule AND has a missing detail: a definite exclusion applies, so exclude.
    d = screen(make_facts(total_sample_size=SampleSize()), make_record(year=2014))
    assert d.decision == "exclude"


# --- Publication-type metadata (found in a live PubMed run) -------------------
@pytest.mark.parametrize("types", [["Meta-Analysis"], ["Systematic Review", "Meta-Analysis"],
                                   ["Review"], ["Observational Study"]])
def test_reviews_and_meta_analyses_are_excluded_even_if_ai_says_randomised(types):
    record = make_record()
    record.publication_types = types
    d = screen(make_facts(), record)  # the AI said "randomised: yes" to everything
    assert d.decision == "exclude"
    assert "not a primary randomised trial" in d.reasons[0]


def test_rct_publication_type_is_not_excluded():
    record = make_record()
    record.publication_types = ["Randomized Controlled Trial", "Journal Article"]
    assert screen(make_facts(), record).decision == "include"


# --- Quote checking (anti-hallucination) -------------------------------------
def test_invented_quote_becomes_unclear():
    fake = Fact(answer="yes", quote="participants were randomly assigned by computer")
    d = screen(make_facts(randomised=fake))
    assert d.decision == "needs_review"
    assert any("quote not found" in r for r in d.reasons)


def test_invented_sample_size_becomes_unknown():
    d = screen(make_facts(total_sample_size=SampleSize(value=300, quote="300 adults were randomized")))
    assert d.decision == "needs_review"


def test_number_must_appear_in_its_quote():
    # Quote is real, but the number 999 is not in it.
    d = screen(make_facts(total_sample_size=SampleSize(value=999, quote="enrolled 240 adults")))
    assert d.decision == "needs_review"
    assert any("number not in its quote" in r for r in d.reasons)


def test_quote_matching_ignores_case_and_spacing():
    d = screen(make_facts(randomised=Fact(answer="yes", quote="THIS  randomized placebo-controlled   trial.")))
    assert d.decision == "include"


# --- Quote repair: one targeted retry (found in a live run on the fallback model) ---
STITCHED = Fact(answer="yes", quote="received metformin or placebo outcome")  # not in the text
REAL = Fact(answer="yes", quote="Participants received metformin or placebo")


def test_quote_repair_fixes_a_stitched_quote():
    calls = []

    def repairer(record, previous, problems):
        calls.append(problems)
        return make_facts(metformin_is_tested_treatment=REAL)

    d = screen_record(make_record(), extractor=lambda r: make_facts(metformin_is_tested_treatment=STITCHED),
                      repairer=repairer)
    assert d.decision == "include"
    assert len(calls) == 1
    assert "received metformin or placebo outcome" in calls[0][0]  # the AI is told the exact bad quote


def test_quote_repair_is_tried_only_once_then_needs_review():
    calls = []

    def stubborn(record, previous, problems):
        calls.append(1)
        return make_facts(metformin_is_tested_treatment=STITCHED)  # still wrong

    d = screen_record(make_record(), extractor=lambda r: make_facts(metformin_is_tested_treatment=STITCHED),
                      repairer=stubborn)
    assert d.decision == "needs_review" and len(calls) == 1


def test_quote_repair_failure_is_safe():
    def broken(record, previous, problems):
        raise LLMUnavailableError("busy")

    d = screen_record(make_record(), extractor=lambda r: make_facts(metformin_is_tested_treatment=STITCHED),
                      repairer=broken)
    assert d.decision == "needs_review"
    assert any("quote repair failed" in r for r in d.reasons)


def test_no_repair_when_quotes_are_fine():
    def should_not_run(*args):
        raise AssertionError("repair should not be called")

    assert screen_record(make_record(), extractor=lambda r: make_facts(),
                         repairer=should_not_run).decision == "include"


# --- Graceful failure ---------------------------------------------------------
def test_ai_failure_becomes_needs_review_not_crash():
    def broken(record):
        raise LLMUnavailableError("model busy")

    d = screen_record(make_record(), extractor=broken)
    assert d.decision == "needs_review" and "extraction failed" in d.reasons[0]


def test_missing_abstract_skips_ai_and_needs_review():
    called = []
    d = screen_record(make_record(abstract=""), extractor=lambda r: called.append(r))
    assert d.decision == "needs_review" and not called


# --- The real AI on the 8 synthetic studies -----------------------------------
EXPECTED = {
    "SYN001": "include", "SYN002": "include", "SYN008": "include",
    "SYN003": "needs_review",
    "SYN004": "exclude", "SYN005": "exclude", "SYN006": "exclude", "SYN007": "exclude",
}
EXPECTED_REASON = {
    "SYN003": "sample size", "SYN004": "2014", "SYN005": "animal",
    "SYN006": "50 or fewer", "SYN007": "non-randomised",
}


@pytest.mark.live
def test_live_synthetic_decisions_match_expected():
    decisions = {d.record_id: d for d in screen_records(load_synthetic_records())}
    assert {k: d.decision for k, d in decisions.items()} == EXPECTED
    for record_id, word in EXPECTED_REASON.items():
        assert any(word in r for r in decisions[record_id].reasons), (record_id, decisions[record_id].reasons)
