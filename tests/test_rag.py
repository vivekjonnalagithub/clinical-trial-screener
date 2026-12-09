"""Tests for the synthetic RAG knowledge base.

Run with:  python -m pytest -v
"""
import pytest

from screener.rag import SyntheticKnowledgeBase, load_synthetic_records

SCOPE_QUERY = "metformin cardiovascular outcomes in adults with type 2 diabetes"


@pytest.fixture(scope="module")
def kb():
    # Building the index loads the embedding model once for all tests.
    return SyntheticKnowledgeBase(load_synthetic_records())


def test_loads_all_eight_synthetic_records():
    records = load_synthetic_records()
    assert [r.record_id for r in records] == [f"SYN00{i}" for i in range(1, 9)]
    assert all(r.source_type == "synthetic" and r.pmid is None for r in records)


def test_on_topic_query_retrieves_all_eight(kb):
    # High recall: every record is on topic, even ones the Checker will exclude.
    hits = kb.search(SCOPE_QUERY)
    assert {h.record.record_id for h in hits} == {f"SYN00{i}" for i in range(1, 9)}
    assert all(h.retrieved_by == "rag:synthetic" for h in hits)


def test_results_are_sorted_best_first(kb):
    scores = [h.score for h in kb.search(SCOPE_QUERY)]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query",
    ["best pizza recipe", "knee replacement surgery physiotherapy", "insulin dosing in children"],
)
def test_off_topic_query_returns_nothing(kb, query):
    # Empty results are a valid answer, not an error.
    assert kb.search(query) == []


@pytest.mark.parametrize("bad_query", ["", "   ", "x" * 501])
def test_invalid_query_is_rejected(kb, bad_query):
    with pytest.raises(ValueError):
        kb.search(bad_query)


def test_source_text_is_kept_for_citation(kb):
    hit = kb.search(SCOPE_QUERY)[0]
    assert hit.record.abstract and hit.record.title
    assert hit.record.citation().startswith("[SYN")
