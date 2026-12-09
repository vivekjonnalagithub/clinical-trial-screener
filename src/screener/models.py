"""Shared data shapes passed between agents.

Every study, whether it comes from the synthetic file or from live PubMed,
becomes a `Record`. Using one shape everywhere means each agent knows exactly
what it receives, and Pydantic rejects malformed data early.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# "synthetic" = fictional test fixtures; "pubmed" = real papers from live search.
# This label is how we keep synthetic and real findings clearly separate.
SourceType = Literal["synthetic", "pubmed"]


class Record(BaseModel):
    """One study, with its original text kept for citation."""

    record_id: str = Field(min_length=1)  # e.g. "SYN001" or "PMID:38123456"
    source_type: SourceType
    title: str = Field(min_length=1)
    # Empty when PubMed has no abstract. We never invent text to fill it;
    # the Eligibility agent marks such records "needs review".
    abstract: str = ""
    publication_year: Optional[int] = None
    publication_types: list[str] = Field(default_factory=list)
    pmid: Optional[str] = None
    url: Optional[str] = None

    def citation(self) -> str:
        """Short label used in summaries, e.g. "[SYN001]" or "[PMID:38123456]"."""
        return f"[{self.record_id}]"


class RetrievedRecord(BaseModel):
    """A record returned by a search, with how relevant it looked."""

    record: Record
    # RAG: cosine similarity (1.0 = same meaning, ~0 = unrelated).
    # PubMed: None, because PubMed ranks results itself and gives no score.
    score: Optional[float] = None
    retrieved_by: str  # "rag:synthetic" or "pubmed:esearch"
    rank: Optional[int] = None  # position in the source's own ranking, 1 = first
