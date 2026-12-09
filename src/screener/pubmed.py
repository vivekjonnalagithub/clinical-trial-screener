"""Live PubMed search through NCBI's free E-utilities API.

Two calls, like a library:
1. esearch: search terms -> list of PubMed IDs (the "catalogue numbers")
2. efetch:  those IDs    -> title, abstract, year, publication types (the "books")

Every paper becomes a `Record` with source_type="pubmed", so real papers are
always kept separate from the synthetic ones.

Design choices (worth explaining in the interview):
- "Recent" = published in the last 5 years up to the search date. The search
  date and the date window are returned with the results so they can be stated.
- The query asks for randomised trials on metformin + cardiovascular outcomes
  + type 2 diabetes. This only narrows the search; the Eligibility agent still
  checks every rule itself, because database tags can be wrong or missing.
- At most 20 papers: enough for a demo, and keeps the AI's free quota safe.
- Failures are handled by type (see `_get`):
    timeout / connection error / 429 busy / 5xx server error -> retry with backoff
    other 4xx or an error message from PubMed                -> invalid request, no retry
    zero papers found                                         -> valid empty result, not an error
- Retrieved text is DATA. Nothing in an abstract is ever followed as an instruction.
- No email or personal data is sent to NCBI; only a generic tool name.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from typing import Callable, Optional

import requests
from langsmith import traceable
from pydantic import BaseModel

from screener.models import Record, RetrievedRecord

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _eutils() -> str:
    """PubMed address. PUBMED_EUTILS_URL can point it at a dead server to demonstrate
    a REAL persistent failure (retries, then graceful degradation) in a LangSmith trace."""
    return os.getenv("PUBMED_EUTILS_URL", EUTILS).rstrip("/")
RECENT_YEARS = 5
MAX_RESULTS = 20
TIMEOUT_SECONDS = 15
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 1.0  # waits 1s, then 2s between attempts

# Research scope from the assignment: population + treatment + outcome + design.
# "metformin[ti]" = metformin must be in the TITLE. Tested on 2026-12-09:
#   metformin anywhere in title/abstract -> 186 papers, top 20 full of papers
#   about other drugs (tirzepatide, ginseng, osteoarthritis) that only mention
#   metformin as background therapy.
#   metformin in title -> 61 papers, top 20 mostly about metformin itself.
# We fetch only 20 and the Eligibility agent spends AI quota on each, so here
# precision beats recall. (For the 8 synthetic records we chose high recall
# instead, because checking all of them is cheap.)
DEFAULT_TERM = (
    "metformin[ti]"
    " AND (cardiovascular[tiab] OR \"myocardial infarction\"[tiab]"
    " OR stroke[tiab] OR \"heart failure\"[tiab])"
    " AND (\"type 2 diabetes\"[tiab] OR \"diabetes mellitus, type 2\"[mh])"
    " AND (randomized controlled trial[pt] OR randomized[tiab] OR randomised[tiab])"
)


# --- Errors: each kind of failure has its own name, so callers can react correctly.
class PubMedError(Exception):
    """Base class for PubMed problems."""


class PubMedRequestError(PubMedError):
    """The request itself is invalid (e.g. HTTP 400). Retrying will not help."""


class PubMedUnavailableError(PubMedError):
    """PubMed kept failing (timeouts, 429, 5xx) after all retries were used."""


class PubMedSearchResult(BaseModel):
    """Everything downstream agents need, including how the search was run."""

    query: str
    search_date: str  # ISO date the search ran, e.g. "2026-12-09"
    recent_from: str  # start of the "recent" window, e.g. "2021-12-09"
    total_found: int  # how many papers PubMed matched (we fetch up to MAX_RESULTS)
    records: list[RetrievedRecord]


@traceable(name="PubMed attempt", run_type="tool",
           process_inputs=lambda i: {"endpoint": i["url"].rsplit("/", 1)[-1], "attempt": i["attempt"]},
           process_outputs=lambda r: {"http_status": getattr(r, "status_code", None)})
def _attempt(session, url: str, params: dict, attempt: int):
    """One HTTP request, traced on its own so retries are visible in LangSmith.
    Only the endpoint name and attempt number are logged: never the API key."""
    return session.get(url, params=params, timeout=TIMEOUT_SECONDS)


def _get(
    session: requests.Session,
    url: str,
    params: dict,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """GET with a timeout and bounded retries with exponential backoff."""
    last_problem = "unknown"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = _attempt(session, url, params, attempt)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_problem = type(exc).__name__  # transient: retry
        else:
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429 or resp.status_code >= 500:
                last_problem = f"HTTP {resp.status_code}"  # transient: retry
            else:
                # Invalid request: retrying the same request cannot succeed.
                raise PubMedRequestError(f"PubMed rejected the request: HTTP {resp.status_code}")

        if attempt < MAX_ATTEMPTS:
            wait = BACKOFF_SECONDS * 2 ** (attempt - 1)
            log.warning("PubMed attempt %d/%d failed (%s); retrying in %.0fs",
                        attempt, MAX_ATTEMPTS, last_problem, wait)
            sleep(wait)

    raise PubMedUnavailableError(
        f"PubMed unavailable after {MAX_ATTEMPTS} attempts (last problem: {last_problem})"
    )


def _base_params() -> dict:
    params = {"db": "pubmed", "tool": os.getenv("NCBI_TOOL", "clinical-trial-screener")}
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    return params


def _text(element: Optional[ET.Element]) -> str:
    """All text inside an XML element (titles can contain <i>, <sup> etc.)."""
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _parse_year(article: ET.Element) -> Optional[int]:
    pub_date = article.find(".//Article/Journal/JournalIssue/PubDate")
    if pub_date is not None:
        year = pub_date.findtext("Year") or (pub_date.findtext("MedlineDate") or "")[:4]
        if year.isdigit():
            return int(year)
    electronic = article.findtext(".//Article/ArticleDate/Year")
    return int(electronic) if electronic and electronic.isdigit() else None


def parse_efetch_xml(xml_text: str) -> list[Record]:
    """Turn PubMed's XML into Records. Missing fields stay empty, never invented."""
    root = ET.fromstring(xml_text)
    records = []
    for article in root.findall("PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID")
        title = _text(article.find(".//Article/ArticleTitle"))
        if not pmid or not title:
            continue  # unusable without an ID and a title
        # Structured abstracts have labelled parts (BACKGROUND, METHODS, ...).
        parts = []
        for piece in article.findall(".//Article/Abstract/AbstractText"):
            label = piece.get("Label")
            body = _text(piece)
            if body:
                parts.append(f"{label}: {body}" if label else body)
        records.append(
            Record(
                record_id=f"PMID:{pmid}",
                source_type="pubmed",
                pmid=pmid,
                title=title,
                abstract=" ".join(parts),
                publication_year=_parse_year(article),
                publication_types=[_text(t) for t in article.findall(".//PublicationType")],
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
        )
    return records


@traceable(name="search_pubmed", run_type="retriever",
           process_inputs=lambda i: {"term": i.get("term", DEFAULT_TERM), "max_results": i.get("max_results", MAX_RESULTS)},
           process_outputs=lambda r: {} if r is None else {
               "total_found": r.total_found, "returned": len(r.records),
               "search_date": r.search_date, "recent_from": r.recent_from})
def search_pubmed(
    term: str = DEFAULT_TERM,
    max_results: int = MAX_RESULTS,
    today: Optional[date] = None,
    session: Optional[requests.Session] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> PubMedSearchResult:
    """Search PubMed for recent papers and return them as Records."""
    term = (term or "").strip()
    if not term:
        raise ValueError("Search term is empty")
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100")

    today = today or date.today()
    try:
        recent_from = today.replace(year=today.year - RECENT_YEARS)
    except ValueError:  # 29 February
        recent_from = today.replace(year=today.year - RECENT_YEARS, day=28)
    session = session or requests.Session()

    # Step 1: esearch -> IDs
    search_params = {
        **_base_params(),
        "term": term,
        "retmode": "json",
        "retmax": max_results,
        "sort": "relevance",
        "datetype": "pdat",  # publication date
        "mindate": recent_from.strftime("%Y/%m/%d"),
        "maxdate": today.strftime("%Y/%m/%d"),
    }
    data = _get(session, f"{_eutils()}/esearch.fcgi", search_params, sleep).json()
    result = data.get("esearchresult", {})
    if "ERROR" in result:
        raise PubMedRequestError(f"PubMed reported an error: {result['ERROR']}")
    ids = result.get("idlist", [])
    total = int(result.get("count", 0))

    records: list[Record] = []
    if ids:
        # Step 2: efetch -> details. Pause briefly to respect NCBI's 3 requests/second limit.
        sleep(0.4)
        fetch_params = {**_base_params(), "id": ",".join(ids), "retmode": "xml", "rettype": "abstract"}
        records = parse_efetch_xml(_get(session, f"{_eutils()}/efetch.fcgi", fetch_params, sleep).text)
        # Keep PubMed's relevance order.
        order = {pmid: i for i, pmid in enumerate(ids)}
        records.sort(key=lambda r: order.get(r.pmid, len(order)))

    return PubMedSearchResult(
        query=term,
        search_date=today.isoformat(),
        recent_from=recent_from.isoformat(),
        total_found=total,
        records=[
            RetrievedRecord(record=r, retrieved_by="pubmed:esearch", rank=i)
            for i, r in enumerate(records, start=1)
        ],
    )


def main() -> None:
    """Try it:  python -m screener.pubmed"""
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    term = " ".join(sys.argv[1:]) or DEFAULT_TERM
    try:
        res = search_pubmed(term)
    except PubMedError as exc:
        print(f"Search failed: {exc}")
        sys.exit(1)

    print(f"\nSearch date: {res.search_date}   'Recent' = published {res.recent_from} to {res.search_date}")
    print(f"PubMed matched {res.total_found} paper(s); showing {len(res.records)}.\n")
    if not res.records:
        print("No papers found. This is a valid result, not an error.")
    for hit in res.records:
        r = hit.record
        design = "RCT" if "Randomized Controlled Trial" in r.publication_types else "other"
        no_abs = "  [no abstract]" if not r.abstract else ""
        print(f"{hit.rank:2}. {r.publication_year}  {design:5}  {r.title[:90]}{no_abs}")
        print(f"    {r.url}")


if __name__ == "__main__":
    main()
