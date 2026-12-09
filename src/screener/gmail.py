"""Gmail delivery through the Gmail API with OAuth.

- Scope: gmail.send ONLY (least privilege). The app can send, but cannot read,
  search or delete mail. Trade-off: it also cannot check the Sent folder, so an
  uncertain send must be checked by a human.
- First run opens a browser for consent; the token is saved to secrets/token.json
  (git-ignored) and refreshed automatically afterwards.
- Credentials and tokens are never printed or logged.

Every failure is classified, because it decides what is safe to do next:
  GmailAuthError       missing/invalid credentials or permission  -> definitely NOT sent
  GmailSendFailed      Gmail clearly refused the message (4xx)    -> definitely NOT sent
  GmailSendUncertain   timeout, connection drop or server error   -> MAYBE sent: never resend automatically
There are no automatic retries for sending: sending is not safe to repeat.
"""
from __future__ import annotations

import base64
import logging
import os
import socket
from email.message import EmailMessage
from pathlib import Path

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEND_TIMEOUT_SECONDS = 30


class GmailError(Exception):
    """Base class for Gmail problems."""


class GmailAuthError(GmailError):
    """Credentials missing or rejected. The message was NOT sent."""


class GmailSendFailed(GmailError):
    """Gmail clearly refused the message. It was NOT sent."""


class GmailSendUncertain(GmailError):
    """No clear answer from Gmail. The message MAY have been sent."""


def _path(env_name: str, default: str) -> Path:
    p = Path(os.getenv(env_name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_credentials():
    """Load the saved token, refresh it, or run the one-time browser consent."""
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    credentials_file = _path("GMAIL_CREDENTIALS_FILE", "secrets/credentials.json")
    token_file = _path("GMAIL_TOKEN_FILE", "secrets/token.json")

    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            log.warning("Saved Gmail token could not be refreshed; asking for consent again")
            creds = None
    if not creds or not creds.valid:
        if not credentials_file.exists():
            raise GmailAuthError(f"OAuth client file not found: {credentials_file.name} (see README setup)")
        print("\nA browser window will open to give this app permission to SEND email "
              "(gmail.send only). Choose your test account and click Allow.\n")
        flow = InstalledAppFlow.from_client_secrets_file(str(credentials_file), SCOPES)
        creds = flow.run_local_server(port=0, open_browser=True)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_message(to: str, subject: str, body: str) -> dict:
    """Plain-text email in the base64url "raw" form the Gmail API expects."""
    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    return {"raw": base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")}


def classify_http_status(status: int) -> type[GmailError]:
    """Which kind of failure an HTTP error from Gmail is."""
    if status in (401, 403):
        return GmailAuthError
    if 400 <= status < 500:
        return GmailSendFailed  # Gmail answered and refused: definitely not sent
    return GmailSendUncertain  # 5xx: the server may have processed it before failing


def send_email(to: str, subject: str, body: str) -> str:
    """Send one email and return Gmail's message id. Raises a GmailError subclass."""
    import httplib2
    from google_auth_httplib2 import AuthorizedHttp
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    try:
        creds = get_credentials()
    except GmailError:
        raise
    except Exception as exc:  # consent cancelled, malformed client file, ...
        raise GmailAuthError(f"Could not authorise Gmail: {type(exc).__name__}") from None

    http = AuthorizedHttp(creds, http=httplib2.Http(timeout=SEND_TIMEOUT_SECONDS))
    service = build("gmail", "v1", http=http, cache_discovery=False)
    try:
        response = (service.users().messages()
                    .send(userId="me", body=build_message(to, subject, body))
                    .execute(num_retries=0))  # never retry a send automatically
    except HttpError as exc:
        status = int(getattr(exc.resp, "status", 0) or 0)
        raise classify_http_status(status)(f"Gmail returned HTTP {status}") from None
    except (socket.timeout, TimeoutError, ConnectionError, OSError, httplib2.HttpLib2Error) as exc:
        raise GmailSendUncertain(f"No clear answer from Gmail ({type(exc).__name__})") from None
    message_id = response.get("id", "")
    log.info("Gmail accepted message %s", message_id)
    return message_id
