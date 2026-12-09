"""Tests for the orchestrator (routing, revision loop, failures).

Offline tests replace every agent with a small fake, so they test only the
manager's decisions. The live test runs sample question 1 end to end:
    python -m pytest -v -m live tests/test_graph.py
"""
import pytest

from screener.critic import CriticIssue, CriticReview
from screener.graph import MAX_REVISIONS, Deps, check_question, run_pipeline
from screener.models import Record
from screener.pubmed import PubMedUnavailableError
from screener.summarizer import Synthesis

Q1 = "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"
Q2 = "Which synthetic studies qualify under the screening rules?"
Q3 = "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?"

SYN = Record(record_id="SYN001", source_type="synthetic", title="t", abstract="a", publication_year=2019)
GOOD = Synthesis(synthetic_summary="Findings are mixed [SYN001].", pubmed_summary="", limitations=[])
MAJOR = CriticIssue(severity="major", category="overclaim", problem="too strong", fix="soften")


class Calls:
    """Fake agents that count how often the manager calls them."""

    def __init__(self, verdicts, pubmed_fails=False):
        self.verdicts = list(verdicts)
        self.pubmed_fails = pubmed_fails
        self.writes, self.reviews, self.searches = [], 0, 0

    def deps(self, tmp_path):
        return Deps(
            synthetic_search=self.synthetic_search,
            pubmed_search=self.pubmed_search,
            screen=lambda records: [],
            build_table=lambda records, decisions: [],
            write=self.write,
            review=self.review,
            runs_dir=tmp_path,
        )

    def synthetic_search(self):
        self.searches += 1
        return [SYN]

    def pubmed_search(self):
        if self.pubmed_fails:
            raise PubMedUnavailableError("PubMed unavailable after 3 attempts (last problem: HTTP 503)")
        raise AssertionError("not expected in this test")

    def write(self, question, syn_rows, pub_rows, revision_request=None, previous=None):
        self.writes.append(revision_request)
        return GOOD

    def review(self, question, synthesis, syn_rows, pub_rows):
        self.reviews += 1
        verdict = self.verdicts.pop(0) if self.verdicts else "revise"
        return CriticReview(verdict=verdict, issues=[MAJOR] if verdict == "revise" else [])


# --- Routing -------------------------------------------------------------------
@pytest.mark.parametrize("question, route", [
    (Q1, "synthetic"), (Q2, "synthetic"), (Q3, "pubmed"),
    ("Does metformin lower cardiovascular events in type 2 diabetes?", "both"),
])
def test_routes_sample_questions(question, route):
    assert check_question(question) == (route, None)


@pytest.mark.parametrize("question, reason", [
    ("", "too short"), ("   ", "too short"), ("x" * 501, "longer than"),
    ("What is the best pizza recipe?", "outside the supported scope"),
    ("Does insulin reduce stroke in adults?", "outside the supported scope"),
    ("What about it?", "outside the supported scope"),  # ambiguous
])
def test_invalid_or_off_topic_questions_stop(question, reason):
    route, why = check_question(question)
    assert route is None and reason in why


def test_stopped_question_calls_no_agents(tmp_path):
    fake = Calls([])
    state = run_pipeline("pizza recipe please", fake.deps(tmp_path))
    assert state["stop_reason"] and fake.searches == 0 and fake.writes == []


# --- Revision loop -------------------------------------------------------------
def test_approved_first_time_writes_once(tmp_path):
    fake = Calls(["approve"])
    state = run_pipeline(Q1, fake.deps(tmp_path))
    assert len(fake.writes) == 1 and state["revisions"] == 0


def test_one_revision_then_approve(tmp_path):
    fake = Calls(["revise", "approve"])
    state = run_pipeline(Q1, fake.deps(tmp_path))
    assert state["revisions"] == 1
    assert fake.writes[0] is None  # first draft
    assert "too strong" in fake.writes[1][0]  # the Critic's issue was passed to the Writer


def test_revision_loop_stops_at_limit(tmp_path):
    fake = Calls(["revise"] * 10)  # a Critic that is never satisfied
    state = run_pipeline(Q1, fake.deps(tmp_path))
    assert state["revisions"] == MAX_REVISIONS == 2
    assert len(fake.writes) == 3 and fake.reviews == 3  # draft + 2 rewrites, each reviewed
    assert "Unresolved Critic notes" in state["report"]  # human is told
    assert "REVISE after 2 revision(s)" in state["report"]


# --- Failures ------------------------------------------------------------------
def test_pubmed_down_continues_with_warning(tmp_path):
    fake = Calls(["approve"], pubmed_fails=True)
    question = "Does metformin lower cardiovascular events in type 2 diabetes?"  # route: both
    state = run_pipeline(question, fake.deps(tmp_path))
    assert state["synthetic_records"] == [SYN]  # synthetic part still ran
    assert "Live PubMed search failed" in state["report"]
    assert "but it FAILED" in state["report"]


def test_run_is_saved(tmp_path):
    state = run_pipeline(Q1, Calls(["approve"]).deps(tmp_path))
    run_dir = tmp_path / state["run_id"]
    assert (run_dir / "report.txt").read_text(encoding="utf-8") == state["report"]
    assert (run_dir / "run.json").exists()


# --- Live end to end -------------------------------------------------------------
@pytest.mark.live
def test_live_question_1_end_to_end(tmp_path):
    state = run_pipeline(Q1, Deps(runs_dir=tmp_path))
    assert state["route"] == "synthetic"
    decisions = {d.record_id: d.decision for d in state["synthetic_decisions"]}
    assert [k for k, v in decisions.items() if v == "include"] == ["SYN001", "SYN002", "SYN008"]
    assert "Findings are mixed" in state["report"] or "mixed" in state["synthesis"].synthetic_summary.lower()
    assert state["review"].verdict == "approve" or state["revisions"] == MAX_REVISIONS


def test_failed_pubmed_is_not_reported_as_no_studies(tmp_path):
    state = run_pipeline("Does metformin lower cardiovascular events in type 2 diabetes?",
                         Calls(["approve"], pubmed_fails=True).deps(tmp_path))
    assert "live search failed" in state["report"]
    assert "does NOT mean that no recent trials exist" in state["report"]
    assert "n/a" not in state["report"]
