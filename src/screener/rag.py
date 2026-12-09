"""RAG knowledge base over the synthetic abstracts.

How it works (the "open-book exam" idea):
1. Turn each abstract into an embedding: a list of 384 numbers that captures
   its meaning (a "meaning fingerprint").
2. Store the fingerprints in a FAISS index (a library organised by meaning).
3. To search, fingerprint the question the same way and return the abstracts
   whose fingerprints are closest.

Design choices (worth explaining in the interview):
- Model: all-MiniLM-L6-v2. Small (~90 MB), fast on a laptop CPU, free, good
  enough for 8 short English abstracts. A biomedical model would be a
  possible upgrade for real literature.
- One chunk per record: each abstract is short, so we embed title + abstract
  whole. Splitting would only separate facts the Eligibility agent needs
  together (e.g. sample size and design).
- Cosine similarity via normalised vectors + inner-product index (IndexFlatIP):
  exact search, which is the right choice for 8 records (no approximation needed).
- A minimum score filters out clearly unrelated records, so an off-topic
  question returns "no results" honestly instead of random studies.

What we learned when testing (see tests/test_rag.py):
- On-topic queries scored 0.60-0.80 for all 8 records; off-topic ones
  (pizza, knee surgery) scored <= 0.07; a nearby-but-wrong topic (insulin in
  children) scored ~0.30. The cutoff 0.45 sits in the gap.
- RAG finds the TOPIC, not eligibility: the mouse study (SYN005) is retrieved
  for an on-topic query, and the query "observational, not randomized" ranked
  SYN007 only 5th. So retrieval aims for high recall, and the Eligibility
  agent reads every retrieved record to decide. Never let similarity scores
  make screening decisions.
- A question like "Which synthetic studies qualify?" names no topic and scored
  only 0.18-0.30. So the Search agent searches with the research scope
  (population + treatment + outcome), not the user's raw wording.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Keep the console readable: hide model-download progress bars.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import faiss
import numpy as np

from screener.models import Record, RetrievedRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "synthetic_clinical_abstracts.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MIN_SCORE = 0.45  # tuned on real queries; see notes above and tests/test_rag.py
MAX_QUERY_CHARS = 500


def load_synthetic_records(path: Path = DEFAULT_DATA_PATH) -> list[Record]:
    """Read the JSON file and validate every record (bad data fails loudly)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = [Record(**item) for item in raw["records"]]
    for r in records:
        if r.source_type != "synthetic":
            raise ValueError(f"{r.record_id}: expected source_type 'synthetic'")
    return records


class SyntheticKnowledgeBase:
    """Searchable-by-meaning store of the synthetic abstracts."""

    def __init__(self, records: list[Record], model_name: str = EMBEDDING_MODEL):
        # Imported here because loading the model takes a few seconds.
        from sentence_transformers import SentenceTransformer

        if not records:
            raise ValueError("Knowledge base needs at least one record")
        self.records = records
        self.model = SentenceTransformer(model_name)
        texts = [f"{r.title}. {r.abstract}" for r in records]
        vectors = self._embed(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vectors, dtype="float32")

    def search(
        self, query: str, top_k: int = 8, min_score: float = DEFAULT_MIN_SCORE
    ) -> list[RetrievedRecord]:
        """Return the most relevant records, best first.

        Raises ValueError for an empty or oversized query (an invalid request),
        which is different from a valid query that simply finds nothing ([]).
        """
        query = (query or "").strip()
        if not query:
            raise ValueError("Query is empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"Query is longer than {MAX_QUERY_CHARS} characters")

        k = min(top_k, len(self.records))
        scores, positions = self.index.search(self._embed([query]), k)
        hits = []
        for score, pos in zip(scores[0], positions[0]):
            if pos == -1 or score < min_score:
                continue
            hits.append(
                RetrievedRecord(
                    record=self.records[pos],
                    score=round(float(score), 3),
                    retrieved_by="rag:synthetic",
                )
            )
        return hits


def main() -> None:
    """Try it:  python -m screener.rag "heart attack in mice" """
    query = " ".join(sys.argv[1:]) or "metformin cardiovascular outcomes type 2 diabetes"
    kb = SyntheticKnowledgeBase(load_synthetic_records())
    hits = kb.search(query)
    print(f'\nQuery: "{query}"  ->  {len(hits)} result(s)\n')
    if not hits:
        print("No synthetic records were relevant enough (all below the cutoff).")
    for h in hits:
        r = h.record
        print(f"{h.score:5.3f}  {r.citation():9} {r.publication_year}  {r.title}")


if __name__ == "__main__":
    main()
