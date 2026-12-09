"""Tests for the PubMed search tool.

Most tests use a FAKE PubMed (no internet), so we can pretend it is down,
slow or broken and check our code reacts correctly. One test is marked
"live" and calls the real PubMed:
    python -m pytest -v              # fast, offline tests only
    python -m pytest -v -m live      # the real PubMed test
"""
import json
from datetime import date

import pytest
import requests

from screener.pubmed import (
    PubMedRequestError,
    PubMedUnavailableError,
    parse_efetch_xml,
    search_pubmed,
)

TODAY = date(2026, 12, 9)

EFETCH_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>111</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
        <ArticleTitle>Metformin and <i>cardiovascular</i> events: a randomized trial</ArticleTitle>
        <Abstract>
          <AbstractText Label="METHODS">We randomized 400 adults.</AbstractText>
          <AbstractText Label="RESULTS">Events were similar.</AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>222</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><MedlineDate>2022 Jan-Feb</MedlineDate></PubDate></JournalIssue></Journal>
        <ArticleTitle>A paper without an abstract</ArticleTitle>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    """Plays back a scripted list of responses (or exceptions) in order."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def esearch(ids, count=None):
    return FakeResponse(payload={"esearchresult": {"idlist": ids, "count": str(count or len(ids))}})


def efetch():
    return FakeResponse(text=EFETCH_XML)


def run(script):
    session, waits = FakeSession(script), []
    result = search_pubmed(today=TODAY, session=session, sleep=waits.append)
    return result, session, waits


# --- Parsing ---------------------------------------------------------------
def test_parses_title_abstract_year_and_types():
    first, second = parse_efetch_xml(EFETCH_XML)
    assert first.record_id == "PMID:111" and first.source_type == "pubmed"
    assert first.title == "Metformin and cardiovascular events: a randomized trial"
    assert first.abstract == "METHODS: We randomized 400 adults. RESULTS: Events were similar."
    assert first.publication_year == 2023
    assert first.publication_types == ["Randomized Controlled Trial"]
    assert first.url == "https://pubmed.ncbi.nlm.nih.gov/111/"
    # Missing abstract stays empty: never invented.
    assert second.abstract == "" and second.publication_year == 2022


# --- Normal run ------------------------------------------------------------
def test_normal_search_returns_ranked_records_and_search_window():
    result, session, _ = run([esearch(["222", "111"], count=57), efetch()])
    assert [h.record.pmid for h in result.records] == ["222", "111"]  # PubMed's order kept
    assert [h.rank for h in result.records] == [1, 2]
    assert result.total_found == 57
    assert result.search_date == "2026-12-09" and result.recent_from == "2021-12-09"
    assert len(session.calls) == 2


def test_no_results_is_valid_and_skips_fetch():
    result, session, _ = run([esearch([])])
    assert result.records == [] and result.total_found == 0
    assert len(session.calls) == 1  # no efetch call needed


# --- Temporary failures: retry with backoff --------------------------------
def test_retries_after_server_errors_then_succeeds():
    result, session, waits = run(
        [FakeResponse(503), FakeResponse(429), esearch(["111", "222"]), efetch()]
    )
    assert len(result.records) == 2
    assert waits[:2] == [1.0, 2.0]  # exponential backoff
    assert len(session.calls) == 4


def test_retries_after_timeout():
    result, _, waits = run([requests.Timeout(), esearch(["111", "222"]), efetch()])
    assert len(result.records) == 2 and waits[0] == 1.0


# --- Persistent failure: stop and say so -----------------------------------
def test_gives_up_after_max_attempts():
    with pytest.raises(PubMedUnavailableError, match="after 3 attempts"):
        run([FakeResponse(503), FakeResponse(503), FakeResponse(503)])


# --- Invalid requests: never retry ------------------------------------------
def test_bad_request_is_not_retried():
    session = FakeSession([FakeResponse(400)])
    with pytest.raises(PubMedRequestError):
        search_pubmed(today=TODAY, session=session, sleep=lambda s: None)
    assert len(session.calls) == 1


def test_pubmed_error_message_is_not_retried():
    session = FakeSession([FakeResponse(payload={"esearchresult": {"ERROR": "Invalid query"}})])
    with pytest.raises(PubMedRequestError, match="Invalid query"):
        search_pubmed(today=TODAY, session=session, sleep=lambda s: None)


@pytest.mark.parametrize("term", ["", "   "])
def test_empty_term_is_rejected_before_any_call(term):
    with pytest.raises(ValueError):
        search_pubmed(term=term, session=FakeSession([]))


# --- Real PubMed (run with: python -m pytest -m live) -----------------------
@pytest.mark.live
def test_live_pubmed_search():
    result = search_pubmed(max_results=5)
    assert result.search_date == date.today().isoformat()
    for hit in result.records:
        r = hit.record
        assert r.source_type == "pubmed" and r.url.startswith("https://pubmed.ncbi.nlm.nih.gov/")
        assert r.publication_year is None or r.publication_year >= date.today().year - 5
