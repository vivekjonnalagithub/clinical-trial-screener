"""Command-line entry point: one command runs the whole screener.

    python -m screener.cli "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"

Stage 6 adds the human approval step and Gmail delivery after the report.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langsmith import traceable


def main() -> None:
    load_dotenv()  # API keys + LangSmith tracing settings, from .env (never printed)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Clinical trial literature screener")
    parser.add_argument("question", help="Research question, in quotes")
    parser.add_argument("--no-email", action="store_true",
                        help="Only print the report; skip the approval and email step")
    args = parser.parse_args()

    from screener.graph import run_pipeline

    try:
        state = run_pipeline(args.question)
    finally:
        flush_traces()
    if state.get("stop_reason"):
        print("\n" + state["report"])
        sys.exit(2)
    if args.no_email:
        print("\n" + state["report"])
        print(f"\nRun saved to: {state['run_dir']}")
        return
    try:
        status = approve_and_send(state)
    finally:
        flush_traces()
    print(f"\nRun saved to: {state['run_dir']}")
    sys.exit(1 if status in ("failed", "unknown") else 0)


@traceable(name="approval-and-delivery", run_type="chain",
           process_inputs=lambda i: {"run_id": i["state"]["run_id"], "question": i["state"]["question"]})
def approve_and_send(state: dict) -> str:
    """Human approval gate, then Gmail delivery of the exact approved version."""
    from screener.approval import (Draft, Ledger, deliver, make_subject, review_draft,
                                   save_approval, valid_email)
    from screener.gmail import send_email
    from screener.graph import apply_human_feedback

    to = os.getenv("EMAIL_TO", "").strip()
    if not valid_email(to):
        print("\n" + state["report"])
        print("\nEMAIL_TO in .env is missing or not an email address, so no email can be prepared.")
        return "not_sent"

    current = {"state": state}

    def revise(comments: str) -> str:
        try:
            current["state"] = apply_human_feedback(current["state"], comments)
        finally:
            flush_traces()
        return current["state"]["report"]

    draft, approval = review_draft(Draft(to, make_subject(state["question"]), state["report"]), revise)
    delivery = None
    if approval.decision == "approved":
        print("\nApproved. Sending this exact version once...")
        delivery = deliver(draft, approval.fingerprint, Ledger(), send_email, run_id=state["run_id"])
        print(f"Delivery status: {delivery.status.upper()} - {delivery.detail}")
    elif approval.decision == "rejected":
        print("\nRejected. Nothing was sent.")
    save_approval(Path(state["run_dir"]), draft, approval, delivery)
    return delivery.status if delivery else approval.decision


def flush_traces() -> None:
    """Wait for LangSmith to finish uploading the trace before the program exits.

    Found in testing: a quickly stopped run (off-topic question) exited before the
    background upload finished, which printed a thread error and lost the trace."""
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception as exc:  # tracing must never break the screener itself
        logging.getLogger(__name__).warning("Could not flush traces: %s", exc)


if __name__ == "__main__":
    main()
