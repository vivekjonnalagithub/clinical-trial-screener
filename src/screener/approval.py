"""Human approval gate + idempotent email delivery.

Safety rules (each one has a test in tests/test_approval.py):
1. Nothing is sent without an explicit human "approve".
2. The approval is bound to a FINGERPRINT (SHA-256) of recipient + subject + body.
   Right before sending, the fingerprint is computed again: any change -> no send.
3. Any change (recipient, subject or text) is a new version that needs a new approval.
4. A delivery logbook (runs/delivery_ledger.json) records every version. A version
   that was sent, is being sent, or whose send was UNCERTAIN is never sent again.
5. "Write-ahead": the logbook says "sending" BEFORE Gmail is called. If the program
   crashes mid-send, the version stays "sending" = uncertain, so it is not resent.
6. Uncertain (timeout / connection drop / server error): NO automatic resend. With
   the gmail.send scope we cannot read the Sent folder, so a human must check it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Optional

from langsmith import traceable

from screener.gmail import GmailAuthError, GmailSendFailed, GmailSendUncertain

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_FILE = PROJECT_ROOT / "runs" / "delivery_ledger.json"
MAX_CHANGE_ROUNDS = 3  # bounded: the human can request changes at most 3 times
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

DeliveryStatus = Literal["sending", "sent", "failed", "unknown"]
BLOCKS_RESEND = {"sending", "sent", "unknown"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# The draft and its fingerprint
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Draft:
    to: str
    subject: str
    body: str

    def fingerprint(self) -> str:
        data = json.dumps([self.to.strip().lower(), self.subject, self.body], ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


def make_subject(question: str) -> str:
    q = " ".join(question.split())
    return "Evidence summary: " + (q if len(q) <= 90 else q[:87] + "...")


def valid_email(address: str) -> bool:
    return bool(EMAIL_PATTERN.match(address.strip()))


# ---------------------------------------------------------------------------
# The delivery logbook (one JSON file; survives restarts)
# ---------------------------------------------------------------------------
class Ledger:
    def __init__(self, path: Path = LEDGER_FILE):
        self.path = Path(path)

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: the logbook is never half-written

    def get(self, fingerprint: str) -> Optional[dict]:
        return self._load().get(fingerprint)

    def record(self, fingerprint: str, **fields) -> dict:
        data = self._load()
        entry = data.get(fingerprint, {"history": []})
        entry.update(fields)
        entry["history"].append({"at": now(), **fields})
        data[fingerprint] = entry
        self._save(data)
        return entry


# ---------------------------------------------------------------------------
# Delivery: send the exact approved version at most once
# ---------------------------------------------------------------------------
@dataclass
class DeliveryResult:
    status: Literal["sent", "failed", "unknown", "blocked"]
    detail: str
    message_id: str = ""


Sender = Callable[[str, str, str], str]  # (to, subject, body) -> Gmail message id


@traceable(name="Gmail delivery", run_type="tool",
           process_inputs=lambda i: {"to": i["draft"].to, "subject": i["draft"].subject,
                                     "fingerprint": i["draft"].fingerprint()[:12],
                                     "approved_fingerprint": i["approved_fingerprint"][:12],
                                     "run_id": i.get("run_id", "")},
           process_outputs=lambda r: asdict(r))
def deliver(draft: Draft, approved_fingerprint: str, ledger: Ledger, sender: Sender,
            run_id: str = "") -> DeliveryResult:
    fp = draft.fingerprint()
    if fp != approved_fingerprint:
        return DeliveryResult("blocked", "The email changed after approval. It needs a new approval.")
    previous = ledger.get(fp)
    if previous and previous.get("status") in BLOCKS_RESEND:
        status = previous["status"]
        if status == "sent":
            return DeliveryResult("blocked", f"Already sent (Gmail id {previous.get('message_id')}). "
                                             "Not sending a duplicate.")
        return DeliveryResult("blocked", f"A previous send of this exact version ended as '{status}'. "
                                         "It may have been delivered: check your Gmail Sent folder. "
                                         "Not resending automatically.")

    ledger.record(fp, status="sending", to=draft.to, subject=draft.subject, run_id=run_id)
    try:
        message_id = sender(draft.to, draft.subject, draft.body)
    except (GmailAuthError, GmailSendFailed) as exc:
        ledger.record(fp, status="failed", error=str(exc))
        return DeliveryResult("failed", f"Not sent: {exc}")
    except GmailSendUncertain as exc:
        ledger.record(fp, status="unknown", error=str(exc))
        return DeliveryResult("unknown", f"Delivery uncertain: {exc}. It MAY have been sent. "
                                         "Check your Gmail Sent folder; it will not be resent automatically.")
    except Exception as exc:  # anything unexpected after calling Gmail = uncertain
        ledger.record(fp, status="unknown", error=type(exc).__name__)
        return DeliveryResult("unknown", f"Unexpected error while sending ({type(exc).__name__}). "
                                         "Check your Gmail Sent folder; it will not be resent automatically.")
    ledger.record(fp, status="sent", message_id=message_id)
    return DeliveryResult("sent", f"Sent to {draft.to}", message_id)


# ---------------------------------------------------------------------------
# The human review screen
# ---------------------------------------------------------------------------
@dataclass
class ApprovalRecord:
    decision: Literal["approved", "rejected", "no_decision"]
    decided_at: str
    to: str
    subject: str
    fingerprint: str
    change_rounds: int
    changes: list[str]


Ask = Callable[[str], str]
Reviser = Callable[[str], str]  # human comments -> new body (Writer + Critic run again)


def show_draft(draft: Draft, out: Callable[[str], None] = print) -> None:
    out("\n" + "#" * 70)
    out("EMAIL DRAFT - REVIEW BEFORE SENDING (nothing has been sent)")
    out("#" * 70)
    out(f"To:      {draft.to}")
    out(f"Subject: {draft.subject}")
    out(f"Version: {draft.fingerprint()[:12]}  (fingerprint of recipient + subject + body)")
    out("-" * 70)
    out(draft.body)
    out("-" * 70)


@traceable(name="Human review", run_type="chain",
           process_inputs=lambda i: {"to": i["draft"].to, "subject": i["draft"].subject,
                                     "fingerprint": i["draft"].fingerprint()[:12]},
           process_outputs=lambda r: asdict(r[1]))
def review_draft(draft: Draft, revise: Reviser, ask: Ask = input,
                 out: Callable[[str], None] = print) -> tuple[Draft, ApprovalRecord]:
    """Show the draft and loop until the human approves or rejects.

    Every change produces a new draft that is shown again and needs its own approval.
    Ctrl+C / end of input = no decision = nothing is sent.
    """
    rounds, changes = 0, []

    def record(decision) -> ApprovalRecord:
        return ApprovalRecord(decision, now(), draft.to, draft.subject, draft.fingerprint(), rounds, changes)

    while True:
        show_draft(draft, out)
        try:
            choice = ask("[A]pprove and send, [R]eject, or request [C]hanges? ").strip().lower()
            if choice in ("a", "approve"):
                return draft, record("approved")
            if choice in ("r", "reject"):
                return draft, record("rejected")
            if choice not in ("c", "change", "changes"):
                out("Please type A, R or C.")
                continue
            if rounds >= MAX_CHANGE_ROUNDS:
                out(f"Change limit reached ({MAX_CHANGE_ROUNDS}). Please approve or reject this version.")
                continue
            what = ask("Change [1] recipient, [2] subject, or [3] the summary text? ").strip()
            if what == "1":
                new_to = ask("New recipient email: ").strip()
                if not valid_email(new_to):
                    out("That does not look like an email address. Nothing changed.")
                    continue
                draft, change = Draft(new_to, draft.subject, draft.body), f"recipient -> {new_to}"
            elif what == "2":
                new_subject = " ".join(ask("New subject: ").split())
                if not new_subject:
                    out("Empty subject. Nothing changed.")
                    continue
                draft, change = Draft(draft.to, new_subject[:150], draft.body), "subject changed"
            elif what == "3":
                comments = ask("What should be changed in the summary? ").strip()
                if not comments:
                    out("No comments given. Nothing changed.")
                    continue
                out("Revising: the Writer rewrites the summary and the Critic checks it again...")
                draft, change = Draft(draft.to, draft.subject, revise(comments[:1000])), f"summary: {comments[:200]}"
            else:
                out("Please type 1, 2 or 3.")
                continue
            rounds += 1
            changes.append(change)
            out("\nThis is a NEW version. It needs your approval again.")
        except (EOFError, KeyboardInterrupt):
            out("\nNo decision made. Nothing was sent.")
            return draft, record("no_decision")


def save_approval(run_dir: Path, draft: Draft, approval: ApprovalRecord,
                  delivery: Optional[DeliveryResult]) -> None:
    """Keep evidence of what was approved and what happened, next to the run's report."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "email_final.txt").write_text(
        f"To: {draft.to}\nSubject: {draft.subject}\n\n{draft.body}", encoding="utf-8")
    record = {"approval": asdict(approval),
              "delivery": asdict(delivery) if delivery else {"status": "not_sent"}}
    (run_dir / "approval.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
