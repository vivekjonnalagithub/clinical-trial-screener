"""Orchestrator: connects the agents with LangGraph.

    check_question ──(invalid / off-topic)──> END (clear stop message)
         │ route: synthetic | pubmed | both
         ▼
      search ── (PubMed down -> continue with a warning: graceful degradation)
         ▼
      screen   (Eligibility agent)
         ▼
      write  <──────────────┐ revise, if fewer than MAX_REVISIONS rewrites used
         ▼                  │
      critique ─────────────┘
         ▼ approve, or revision limit reached
      finalize  (render report, save the run to runs/<run_id>/)

Human approval and Gmail delivery come after this graph (see cli.py / Stage 6).

State = one "folder" passed from node to node; each node adds its part.

Routing choices (worth explaining in the interview):
- Sources are chosen with keyword rules, not an AI router: predictable, testable,
  free. Trade-off: less flexible with unusual wording.
- The question must be about metformin (or the synthetic set / screening rules);
  otherwise we stop instead of answering a different question than was asked.
- The synthetic knowledge base is searched with the research scope, not the raw
  question (Stage 1 lesson: "Which studies qualify?" names no topic).

Stopping conditions: invalid input stops at once; PubMed max 3 tries; Gemini max 3
tries per model plus a fallback; Writer <-> Critic max 2 revisions.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from screener.critic import CriticReview, review as critic_review
from screener.eligibility import SCOPE, EligibilityDecision, screen_records
from screener.llm import LLMError, reset_usage, usage_summary
from screener.models import Record
from screener.pubmed import PubMedError, PubMedSearchResult, search_pubmed
from screener.summarizer import EvidenceRow, Synthesis, build_evidence_table, write_synthesis

log = logging.getLogger(__name__)

MAX_REVISIONS = 2
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 500
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"

Route = Literal["synthetic", "pubmed", "both"]


class ScreenerState(TypedDict, total=False):
    question: str
    run_id: str
    route: Route
    stop_reason: str
    warnings: list[str]
    synthetic_records: list[Record]
    pubmed_records: list[Record]
    pubmed_info: Optional[dict]
    synthetic_decisions: list[EligibilityDecision]
    pubmed_decisions: list[EligibilityDecision]
    synthetic_rows: list[EvidenceRow]
    pubmed_rows: list[EvidenceRow]
    synthesis: Synthesis
    review: CriticReview
    revisions: int
    report: str
    run_dir: str


# ---------------------------------------------------------------------------
# Routing (plain code, so it is predictable and testable)
# ---------------------------------------------------------------------------
TOPIC_WORDS = ("metformin",)
SYNTHETIC_WORDS = ("synthetic",)
SCREENING_WORDS = ("screening rule", "qualify", "eligible")
PUBMED_WORDS = ("pubmed", "recent", "published", "live", "real-world", "literature")


def check_question(question: str) -> tuple[Optional[Route], Optional[str]]:
    """Return (route, None) for a valid question, or (None, reason) to stop."""
    q = (question or "").strip().lower()
    if len(q) < MIN_QUESTION_CHARS:
        return None, "The question is empty or too short. Please ask a full question."
    if len(q) > MAX_QUESTION_CHARS:
        return None, f"The question is longer than {MAX_QUESTION_CHARS} characters. Please shorten it."
    about_topic = any(w in q for w in TOPIC_WORDS)
    about_synthetic = any(w in q for w in SYNTHETIC_WORDS) or any(w in q for w in SCREENING_WORDS)
    if not (about_topic or about_synthetic):
        return None, (f"This question is outside the supported scope ({SCOPE}). "
                      "Please ask about metformin, or about the synthetic studies.")
    if any(w in q for w in SYNTHETIC_WORDS):
        return "synthetic", None
    if any(w in q for w in PUBMED_WORDS):
        return "pubmed", None
    return "both", None


# ---------------------------------------------------------------------------
# Dependencies (swappable, so tests can use fakes instead of real AI / APIs)
# ---------------------------------------------------------------------------
_kb = None


def _default_synthetic_search() -> list[Record]:
    global _kb
    from screener.rag import SyntheticKnowledgeBase, load_synthetic_records

    if _kb is None:
        _kb = SyntheticKnowledgeBase(load_synthetic_records())
    return [hit.record for hit in _kb.search(SCOPE)]


@dataclass
class Deps:
    synthetic_search: Callable[[], list[Record]] = _default_synthetic_search
    pubmed_search: Callable[[], PubMedSearchResult] = search_pubmed
    screen: Callable[[list[Record]], list[EligibilityDecision]] = screen_records
    build_table: Callable[[list[Record], list[EligibilityDecision]], list[EvidenceRow]] = build_evidence_table
    write: Callable[..., Synthesis] = write_synthesis
    review: Callable[..., CriticReview] = critic_review
    runs_dir: Path = field(default_factory=lambda: RUNS_DIR)


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------
def build_graph(deps: Optional[Deps] = None):
    deps = deps or Deps()

    def node_check(state: ScreenerState) -> dict:
        route, reason = check_question(state["question"])
        if reason:
            return {"stop_reason": reason, "report": f"Stopped: {reason}"}
        return {"route": route}

    def node_search(state: ScreenerState) -> dict:
        update: dict = {"synthetic_records": [], "pubmed_records": [], "pubmed_info": None}
        warnings = list(state.get("warnings", []))
        if state["route"] in ("synthetic", "both"):
            update["synthetic_records"] = deps.synthetic_search()
        if state["route"] in ("pubmed", "both"):
            try:
                result = deps.pubmed_search()
                update["pubmed_records"] = [h.record for h in result.records]
                update["pubmed_info"] = result.model_dump(exclude={"records"})
            except (PubMedError, ValueError) as exc:
                # Graceful degradation: keep going with what we have, and say so.
                warnings.append(f"Live PubMed search failed: {exc}")
                today = datetime.now().date().isoformat()
                update["pubmed_info"] = {"search_date": today, "recent_from": "n/a",
                                         "total_found": 0, "error": str(exc)}
        update["warnings"] = warnings
        return update

    def node_screen(state: ScreenerState) -> dict:
        return {
            "synthetic_decisions": deps.screen(state["synthetic_records"]),
            "pubmed_decisions": deps.screen(state["pubmed_records"]),
        }

    def node_write(state: ScreenerState) -> dict:
        update: dict = {}
        if "synthetic_rows" not in state:  # first pass: build the evidence tables once
            update["synthetic_rows"] = deps.build_table(state["synthetic_records"], state["synthetic_decisions"])
            update["pubmed_rows"] = deps.build_table(state["pubmed_records"], state["pubmed_decisions"])
        syn_rows = update.get("synthetic_rows", state.get("synthetic_rows", []))
        pub_rows = update.get("pubmed_rows", state.get("pubmed_rows", []))

        previous = state.get("review")
        revising = previous is not None and previous.verdict == "revise"
        if revising:
            update["revisions"] = state.get("revisions", 0) + 1
        try:
            update["synthesis"] = deps.write(
                state["question"], syn_rows, pub_rows,
                revision_request=[i.as_instruction() for i in previous.major_issues] if revising else None,
                previous=state.get("synthesis") if revising else None,
            )
        except LLMError as exc:
            warnings = list(state.get("warnings", [])) + [f"The synthesis could not be written: {exc}"]
            update["warnings"] = warnings
            update["synthesis"] = Synthesis(
                synthetic_summary="", pubmed_summary="",
                limitations=["The written synthesis is missing because the AI model was unavailable; "
                             "see the evidence table and screening decisions."])
        return update

    def node_critique(state: ScreenerState) -> dict:
        return {"review": deps.review(state["question"], state["synthesis"],
                                      state.get("synthetic_rows", []), state.get("pubmed_rows", []))}

    def node_finalize(state: ScreenerState) -> dict:
        report = compose_report(state)
        run_dir = save_run(state, report, deps.runs_dir)
        return {"report": report, "run_dir": str(run_dir)}

    def after_check(state: ScreenerState) -> str:
        return "stop" if state.get("stop_reason") else "search"

    def after_critique(state: ScreenerState) -> str:
        if state["review"].verdict == "revise" and state.get("revisions", 0) < MAX_REVISIONS:
            return "write"
        return "finalize"

    g = StateGraph(ScreenerState)
    g.add_node("check_question", node_check)
    g.add_node("search", node_search)
    g.add_node("screen", node_screen)
    g.add_node("write", node_write)
    g.add_node("critique", node_critique)
    g.add_node("finalize", node_finalize)

    g.add_edge(START, "check_question")
    g.add_conditional_edges("check_question", after_check, {"stop": END, "search": "search"})
    g.add_edge("search", "screen")
    g.add_edge("screen", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", after_critique, {"write": "write", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()


def compose_report(state: ScreenerState) -> str:
    from screener.report import render_report

    report = render_report(
        state["question"], state["synthesis"],
        state.get("synthetic_rows", []), state.get("pubmed_rows", []),
        state.get("synthetic_decisions", []), state.get("pubmed_decisions", []),
        pubmed_info=state.get("pubmed_info"), review=state.get("review"),
        revisions_used=state.get("revisions", 0),
    )
    usage = usage_summary()
    warnings = list(state.get("warnings", [])) + usage["breaker_events"]
    if warnings:
        report += "\n\nRun warnings:\n" + "\n".join(f"- {w}" for w in warnings)
    if usage["calls_by_model"]:
        used = ", ".join(f"{m}: {n}" for m, n in sorted(usage["calls_by_model"].items()))
        report += f"\n\nAI calls by model (cache = saved answer reused): {used}"
    return report


def apply_human_feedback(state: ScreenerState, comments: str, deps: Optional[Deps] = None) -> ScreenerState:
    """The reviewer asked for changes: the Writer rewrites with their comments, the
    Critic checks the new text, and the report is rebuilt. Screening decisions and the
    evidence table do NOT change: a human comment cannot include or exclude a study.

    Returns the updated state; the caller shows the new version for a NEW approval."""
    deps = deps or Deps()
    new_state: ScreenerState = dict(state)  # type: ignore[assignment]
    syn_rows, pub_rows = state.get("synthetic_rows", []), state.get("pubmed_rows", [])
    try:
        new_state["synthesis"] = deps.write(
            state["question"], syn_rows, pub_rows,
            revision_request=[f"Human reviewer request: {comments}"], previous=state.get("synthesis"))
    except LLMError as exc:
        new_state["warnings"] = list(state.get("warnings", [])) + [f"Human-requested revision failed: {exc}"]
        return new_state
    new_state["review"] = deps.review(state["question"], new_state["synthesis"], syn_rows, pub_rows)
    new_state["report"] = compose_report(new_state)
    save_run(new_state, new_state["report"], Path(state["run_dir"]).parent)
    return new_state


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def save_run(state: ScreenerState, report: str, runs_dir: Path) -> Path:
    """Save the report and a machine-readable record of the run (evidence for review)."""
    run_dir = Path(runs_dir) / state["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.txt").write_text(report, encoding="utf-8")
    summary = {
        "run_id": state["run_id"],
        "question": state["question"],
        "route": state.get("route"),
        "revisions": state.get("revisions", 0),
        "critic_verdict": state["review"].verdict if state.get("review") else None,
        "warnings": state.get("warnings", []),
        "ai_usage": usage_summary(),
        "pubmed_info": state.get("pubmed_info"),
        "decisions": [d.model_dump(exclude={"facts"}) for d in
                      state.get("synthetic_decisions", []) + state.get("pubmed_decisions", [])],
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir


def run_pipeline(question: str, deps: Optional[Deps] = None) -> ScreenerState:
    """Run the whole graph once and return the final state."""
    graph = build_graph(deps)
    reset_usage()
    initial: ScreenerState = {"question": question, "run_id": new_run_id(), "warnings": [], "revisions": 0}
    return graph.invoke(initial, config={"run_name": "clinical-trial-screener", "recursion_limit": 25})
