"""Command-line entry point: one command runs the whole screener.

    python -m screener.cli "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"

Stage 6 adds the human approval step and Gmail delivery after the report.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()  # API keys + LangSmith tracing settings, from .env (never printed)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Clinical trial literature screener")
    parser.add_argument("question", help="Research question, in quotes")
    args = parser.parse_args()

    from screener.graph import run_pipeline

    try:
        state = run_pipeline(args.question)
    finally:
        flush_traces()
    print()
    print(state["report"])
    if state.get("stop_reason"):
        sys.exit(2)
    print(f"\nRun saved to: {state['run_dir']}")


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
