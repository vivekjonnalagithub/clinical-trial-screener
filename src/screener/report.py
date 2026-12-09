"""Builds the final plain-text report: shown to the human for approval and,
if approved, sent by email exactly as shown.

Layout:
  1. Question + disclaimer
  2. Synthetic evidence (clearly labelled fictional): table + synthesis
  3. Live PubMed evidence (search date, "recent" window): table + synthesis
  4. Screening decisions with reasons (included / excluded / needs review)
  5. Limitations + any unresolved Critic notes
"""
from __future__ import annotations

from typing import Optional

from screener.critic import CriticReview
from screener.eligibility import EligibilityDecision
from screener.summarizer import EvidenceRow, Synthesis

LABELS = {"include": "INCLUDED", "exclude": "EXCLUDED", "needs_review": "NEEDS REVIEW"}
DISCLAIMER = ("Prototype output for an assessment exercise. This is not medical advice. "
              "Screening rules are assessment rules, not a clinical guideline.")


def _table(rows: list[EvidenceRow]) -> list[str]:
    lines = []
    for r in rows:
        lines += [
            f"[{r.record_id}] {r.title} ({r.year})",
            f"    Participants: {r.total_participants or 'not reported'} | Compared with: {r.comparator}",
            f"    Outcome: {r.outcome} | Follow-up: {r.follow_up}",
            f"    Events - metformin: {r.metformin_events} | comparator: {r.comparator_events}",
            f"    Confidence interval / p value: {r.effect_estimate}",
        ]
        if r.url:
            lines.append(f"    Link: {r.url}")
        if r.stated_gaps:
            lines.append(f"    Gaps stated in abstract: {r.stated_gaps}")
        for w in r.warnings:
            lines.append(f"    Warning: {w}")
    return lines


def _decisions(decisions: list[EligibilityDecision]) -> list[str]:
    lines = []
    for d in decisions:
        lines.append(f"[{d.record_id}] {LABELS[d.decision]} - {d.title[:80]}")
        for reason in d.reasons:
            lines.append(f"    - {reason}")
        evidence = [c for c in d.checks if c.quote and c.status == ("fail" if d.decision == "exclude" else "pass")]
        for c in evidence[:2]:
            lines.append(f'      Source text: "{c.quote}"')
    return lines


def render_report(
    question: str,
    synthesis: Synthesis,
    synthetic_rows: list[EvidenceRow],
    pubmed_rows: list[EvidenceRow],
    synthetic_decisions: list[EligibilityDecision],
    pubmed_decisions: list[EligibilityDecision],
    pubmed_info: Optional[dict] = None,
    review: Optional[CriticReview] = None,
    revisions_used: int = 0,
) -> str:
    out = [f"Research question: {question}", "", DISCLAIMER, ""]

    if synthetic_decisions:
        out += ["=" * 70, "SYNTHETIC TEST DATA (fictional records - not real medical evidence)", "=" * 70]
        out += ["Synthesis:", synthesis.synthetic_summary or "No synthetic studies met all screening rules.", ""]
        if synthetic_rows:
            out += ["Evidence table (included studies only):"] + _table(synthetic_rows) + [""]

    if pubmed_info is not None:
        out += ["=" * 70, "LIVE PUBMED RESULTS (real publications)", "=" * 70]
        if pubmed_info.get("error"):
            # Found in a failure run: the line said "'Recent' = published n/a to ...".
            out.append(f"Search attempted on {pubmed_info['search_date']}, but it FAILED: {pubmed_info['error']}")
            out += ["", "Synthesis:", "No PubMed results are available because the live search failed. "
                    "This does NOT mean that no recent trials exist.", ""]
        else:
            out.append(f"Searched on {pubmed_info['search_date']}. 'Recent' = published "
                       f"{pubmed_info['recent_from']} to {pubmed_info['search_date']}. "
                       f"PubMed matched {pubmed_info['total_found']}; screened {len(pubmed_decisions)}.")
            out += ["", "Synthesis:", synthesis.pubmed_summary or "No recent PubMed studies met all screening rules.", ""]
        if pubmed_rows:
            out += ["Evidence table (included studies only):"] + _table(pubmed_rows) + [""]

    out += ["=" * 70, "SCREENING DECISIONS", "=" * 70]
    # Sorted by ID so a reader can find a study quickly (search order is kept in run.json).
    out += _decisions(sorted(synthetic_decisions, key=lambda d: d.record_id)
                      + sorted(pubmed_decisions, key=lambda d: d.record_id)) + [""]

    out += ["=" * 70, "LIMITATIONS", "=" * 70]
    out += [f"- {item}" for item in synthesis.limitations] or ["- None stated."]

    if review is not None:
        remaining = review.issues
        out += ["", f"Critic review: {review.verdict.upper()} after {revisions_used} revision(s)."]
        if not review.ai_review_completed:
            out.append("Note: the AI part of the review did not complete; read with extra care.")
        if remaining:
            out.append("Unresolved Critic notes (shown for transparency):")
            out += [f"- ({i.severity}) {i.problem}" for i in remaining]
    return "\n".join(out)
