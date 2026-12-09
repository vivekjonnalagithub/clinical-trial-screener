"""Tests for the human approval gate and idempotent delivery.

A fake Gmail records every send, so these tests never send real email.
"""
import json

import pytest

from screener.approval import Draft, Ledger, deliver, review_draft, save_approval
from screener.gmail import (GmailAuthError, GmailSendFailed, GmailSendUncertain,
                            build_message, classify_http_status)
from screener.graph import apply_human_feedback, run_pipeline
from screener.summarizer import Synthesis

DRAFT = Draft("me@example.com", "Evidence summary: metformin", "Findings are mixed [SYN001].")


class FakeGmail:
    def __init__(self, fail_with=None):
        self.sent, self.fail_with = [], fail_with

    def __call__(self, to, subject, body):
        if self.fail_with:
            raise self.fail_with
        self.sent.append((to, subject, body))
        return f"msg-{len(self.sent)}"


def answers(*replies):
    """Fake keyboard: returns the given replies in order."""
    it = iter(replies)
    return lambda prompt: next(it)


def silent(_):
    pass


def no_revise(_):
    raise AssertionError("the Writer should not be called")


# --- Fingerprint -----------------------------------------------------------------
def test_fingerprint_changes_when_anything_changes():
    fp = DRAFT.fingerprint()
    assert Draft(DRAFT.to, DRAFT.subject, DRAFT.body).fingerprint() == fp
    assert Draft("other@example.com", DRAFT.subject, DRAFT.body).fingerprint() != fp
    assert Draft(DRAFT.to, DRAFT.subject + "!", DRAFT.body).fingerprint() != fp
    assert Draft(DRAFT.to, DRAFT.subject, DRAFT.body + " ").fingerprint() != fp


# --- Review screen ---------------------------------------------------------------
def test_reject_sends_nothing():
    _, approval = review_draft(DRAFT, no_revise, ask=answers("r"), out=silent)
    assert approval.decision == "rejected"


def test_ctrl_c_means_no_decision():
    def interrupted(prompt):
        raise KeyboardInterrupt

    _, approval = review_draft(DRAFT, no_revise, ask=interrupted, out=silent)
    assert approval.decision == "no_decision"


def test_changed_recipient_needs_a_new_approval():
    draft, approval = review_draft(DRAFT, no_revise, ask=answers("c", "1", "new@example.com", "a"), out=silent)
    assert approval.decision == "approved"
    assert draft.to == "new@example.com"
    assert approval.fingerprint == draft.fingerprint() != DRAFT.fingerprint()
    assert approval.changes == ["recipient -> new@example.com"]


def test_invalid_recipient_is_refused():
    draft, _ = review_draft(DRAFT, no_revise, ask=answers("c", "1", "not-an-email", "a"), out=silent)
    assert draft.to == DRAFT.to


def test_text_change_goes_through_the_writer_and_is_shown_again():
    shown = []
    draft, approval = review_draft(DRAFT, lambda comments: f"REVISED: {comments}",
                                   ask=answers("c", "3", "mention the follow-up", "a"), out=shown.append)
    assert draft.body == "REVISED: mention the follow-up"
    assert "REVISED: mention the follow-up" in shown  # the new version was shown before approval
    assert approval.decision == "approved" and approval.change_rounds == 1


def test_change_requests_are_bounded():
    replies = ["c", "2", "s1", "c", "2", "s2", "c", "2", "s3", "c", "r"]
    draft, approval = review_draft(DRAFT, no_revise, ask=answers(*replies), out=silent)
    assert approval.change_rounds == 3 and draft.subject == "s3"
    assert approval.decision == "rejected"


# --- Delivery ----------------------------------------------------------------------
def test_approved_version_is_sent_exactly_once(tmp_path):
    gmail, ledger = FakeGmail(), Ledger(tmp_path / "ledger.json")
    first = deliver(DRAFT, DRAFT.fingerprint(), ledger, gmail)
    second = deliver(DRAFT, DRAFT.fingerprint(), ledger, gmail)  # e.g. the user runs it again
    assert first.status == "sent" and first.message_id == "msg-1"
    assert second.status == "blocked" and "Already sent" in second.detail
    assert len(gmail.sent) == 1
    assert gmail.sent[0] == (DRAFT.to, DRAFT.subject, DRAFT.body)  # the exact approved version


def test_content_changed_after_approval_is_blocked(tmp_path):
    gmail = FakeGmail()
    approved_fp = DRAFT.fingerprint()
    tampered = Draft(DRAFT.to, DRAFT.subject, DRAFT.body + " Metformin is proven safe.")
    result = deliver(tampered, approved_fp, Ledger(tmp_path / "ledger.json"), gmail)
    assert result.status == "blocked" and gmail.sent == []


def test_uncertain_send_is_never_resent(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json")
    result = deliver(DRAFT, DRAFT.fingerprint(), ledger, FakeGmail(GmailSendUncertain("timeout")))
    assert result.status == "unknown" and "Sent folder" in result.detail

    working_gmail = FakeGmail()
    again = deliver(DRAFT, DRAFT.fingerprint(), ledger, working_gmail)
    assert again.status == "blocked" and working_gmail.sent == []


@pytest.mark.parametrize("error", [GmailSendFailed("HTTP 400"), GmailAuthError("bad token")])
def test_clear_failure_can_be_tried_again(tmp_path, error):
    ledger = Ledger(tmp_path / "ledger.json")
    assert deliver(DRAFT, DRAFT.fingerprint(), ledger, FakeGmail(error)).status == "failed"
    gmail = FakeGmail()
    assert deliver(DRAFT, DRAFT.fingerprint(), ledger, gmail).status == "sent"  # definitely not sent before
    assert len(gmail.sent) == 1


def test_crash_during_send_counts_as_uncertain(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json")
    ledger.record(DRAFT.fingerprint(), status="sending")  # program died while Gmail was being called
    gmail = FakeGmail()
    assert deliver(DRAFT, DRAFT.fingerprint(), ledger, gmail).status == "blocked"
    assert gmail.sent == []


def test_ledger_keeps_history(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json")
    deliver(DRAFT, DRAFT.fingerprint(), ledger, FakeGmail())
    entry = json.loads((tmp_path / "ledger.json").read_text())[DRAFT.fingerprint()]
    assert entry["status"] == "sent"
    assert [h["status"] for h in entry["history"]] == ["sending", "sent"]


def test_approval_and_delivery_are_recorded(tmp_path):
    _, approval = review_draft(DRAFT, no_revise, ask=answers("a"), out=silent)
    result = deliver(DRAFT, approval.fingerprint, Ledger(tmp_path / "ledger.json"), FakeGmail())
    save_approval(tmp_path, DRAFT, approval, result)
    saved = json.loads((tmp_path / "approval.json").read_text())
    assert saved["approval"]["decision"] == "approved"
    assert saved["delivery"]["status"] == "sent"
    assert DRAFT.body in (tmp_path / "email_final.txt").read_text(encoding="utf-8")


# --- Gmail helpers ----------------------------------------------------------------------
@pytest.mark.parametrize("status, kind", [(401, GmailAuthError), (403, GmailAuthError),
                                          (400, GmailSendFailed), (500, GmailSendUncertain),
                                          (503, GmailSendUncertain)])
def test_gmail_errors_are_classified(status, kind):
    assert classify_http_status(status) is kind


def test_message_is_base64url_encoded():
    import base64

    raw = build_message("me@example.com", "Hi", "Body text")["raw"]
    decoded = base64.urlsafe_b64decode(raw).decode()
    assert "To: me@example.com" in decoded and "Subject: Hi" in decoded and "Body text" in decoded


# --- Human feedback goes back through Writer + Critic -------------------------------------
def test_human_feedback_rewrites_and_rechecks(tmp_path):
    from tests.test_graph import Q1, Calls

    calls = Calls(["approve", "approve"])
    deps = calls.deps(tmp_path)
    state = run_pipeline(Q1, deps)

    def writer(question, syn_rows, pub_rows, revision_request=None, previous=None):
        calls.writes.append(revision_request)
        return Synthesis(synthetic_summary="Findings are mixed; follow-up differed [SYN001].",
                         pubmed_summary="", limitations=[])

    deps.write = writer
    new_state = apply_human_feedback(state, "mention that follow-up differed", deps)
    assert calls.writes[-1] == ["Human reviewer request: mention that follow-up differed"]
    assert calls.reviews == 2  # the Critic checked the human-requested version too
    assert "follow-up differed" in new_state["synthesis"].synthetic_summary
    assert new_state["report"] != "" and (tmp_path / state["run_id"] / "report.txt").exists()
    assert new_state["synthetic_decisions"] == state["synthetic_decisions"]  # decisions unchanged
