"""Small helper for talking to Gemini. Every agent uses this one function.

What it adds on top of the plain Gemini API:
- Structured output: the AI must reply in a fixed JSON form (a Pydantic model),
  which is validated. A broken reply is retried once, then reported as an error.
- Temperature 0: the most consistent answers for the same input.
- Retries with backoff for temporary problems (429 busy / 5xx / timeouts).
  429 "quota exceeded" waits longer, because free-tier limits are per minute.
- Fallback model: if the main model stays unavailable, try the backup model.
- Bad credentials / invalid requests are NOT retried: they cannot fix themselves.
- Disk cache: the same question returns the saved answer, so re-running tests
  does not spend free quota. The cache lives in runs/ (git-ignored).
- Circuit breaker (added after testing): once a model has failed all its retries,
  it is skipped for BREAKER_COOLDOWN_SECONDS and calls go straight to the fallback.
  Found in a live PubMed run: the main model's free quota ran out, and every paper
  wasted ~45s retrying it before falling back (20 papers = ~15 minutes). Bad
  credentials never trip the breaker; they stop immediately instead.
- Usage is counted per model, so the report can say which model did the work.
- The API key is read from the environment and never printed or logged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, TypeVar

import httpx
from langsmith import traceable
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "runs" / "llm_cache"
TIMEOUT_MS = 60_000
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0  # 2s, then 4s
QUOTA_BACKOFF_SECONDS = 15.0  # 429: 15s, then 30s
TRANSIENT_CODES = {429, 500, 502, 503, 504}
BREAKER_COOLDOWN_SECONDS = 300  # skip a failed model for 5 minutes

# --- Circuit breaker + usage, shared by all agents in this process -------------
_breaker_until: dict[str, float] = {}  # model -> time when it may be tried again
_usage: Counter = Counter()  # model -> successful calls (cache hits counted as "cache")
_events: list[str] = []  # human-readable breaker events for the run report


def reset_usage() -> None:
    """Start a fresh count for a new run (breaker state is kept on purpose)."""
    _usage.clear()
    _events.clear()


def usage_summary() -> dict:
    return {"calls_by_model": dict(_usage), "breaker_events": list(_events)}


def _trip(model: str, now: float, reason: str) -> None:
    _breaker_until[model] = now + BREAKER_COOLDOWN_SECONDS
    message = (f"{model} paused for {BREAKER_COOLDOWN_SECONDS // 60} minutes after repeated "
               f"failures ({reason}); using the fallback model meanwhile")
    _events.append(message)
    log.warning(message)


class LLMError(Exception):
    """Base class for model problems."""


class LLMRequestError(LLMError):
    """Bad key, missing key or invalid request. Retrying will not help."""


class LLMUnavailableError(LLMError):
    """The model stayed busy or unreachable after all retries."""


class LLMOutputError(LLMError):
    """The model replied, but not in the required form, even after a retry."""


_client = None


def _get_client():
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types

        load_dotenv()
        key = os.getenv("GEMINI_API_KEY", "")
        if not key or key.startswith("your-"):
            raise LLMRequestError("GEMINI_API_KEY is missing from .env")
        _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    return _client


def _models() -> list[str]:
    primary = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    return [primary] if fallback in ("", primary) else [primary, fallback]


def _cache_path(system: str, prompt: str, schema: type[BaseModel]) -> Path:
    blob = json.dumps(
        {"system": system, "prompt": prompt, "schema": schema.model_json_schema(), "model": _models()[0]},
        sort_keys=True,
    )
    return CACHE_DIR / f"{hashlib.sha256(blob.encode()).hexdigest()[:32]}.json"


@traceable(name="Gemini attempt", run_type="llm",
           process_inputs=lambda i: {"model": i["model"], "attempt": i["attempt"], "prompt": i["prompt"][:4000]},
           process_outputs=lambda o: {"text": (getattr(o, "text", "") or "")[:4000]})
def _gemini_attempt(model: str, prompt: str, config, attempt: int):
    """One request to Gemini. Traced on its own so every retry is visible in LangSmith.
    Only the model, attempt number and prompt are logged: never the API key."""
    return _get_client().models.generate_content(model=model, contents=prompt, config=config)


def _call_model(
    model: str, system: str, prompt: str, schema: type[T], sleep: Callable[[float], None]
) -> T:
    """One model, with bounded retries. Raises a specific LLMError on failure."""
    from google.genai import errors, types

    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        response_mime_type="application/json",
        response_schema=schema,
    )
    bad_outputs = 0
    last_problem = "unknown"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = BACKOFF_SECONDS * 2 ** (attempt - 1)
        try:
            resp = _gemini_attempt(model, prompt, config, attempt)
            return schema.model_validate_json(resp.text or "")
        except ValidationError as exc:
            bad_outputs += 1
            last_problem = f"invalid output ({exc.error_count()} problem(s))"
            if bad_outputs > 1:
                raise LLMOutputError(f"{model} gave invalid output twice") from None
            wait = 0
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in (401, 403):
                raise LLMRequestError(f"Gemini rejected the API key (HTTP {code})") from None
            if code == 404:
                raise LLMUnavailableError(f"{model} is not available (HTTP 404)") from None
            if code not in TRANSIENT_CODES:
                raise LLMRequestError(f"Gemini rejected the request (HTTP {code})") from None
            last_problem = f"HTTP {code}"
            if code == 429:
                wait = QUOTA_BACKOFF_SECONDS * 2 ** (attempt - 1)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_problem = type(exc).__name__

        if attempt < MAX_ATTEMPTS:
            log.warning("%s attempt %d/%d failed (%s); retrying in %.0fs",
                        model, attempt, MAX_ATTEMPTS, last_problem, wait)
            sleep(wait)
    raise LLMUnavailableError(f"{model} unavailable after {MAX_ATTEMPTS} attempts ({last_problem})")


@traceable(name="generate_structured", run_type="chain",
           process_inputs=lambda i: {"schema": i["schema"].__name__, "use_cache": i.get("use_cache", True)})
def generate_structured(
    system: str,
    prompt: str,
    schema: type[T],
    use_cache: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Ask Gemini and get back a validated `schema` object.

    Tries the main model, then the fallback model if the main one is unavailable.
    Models paused by the circuit breaker are skipped. If every model is paused,
    fail fast instead of waiting (callers turn this into "needs review").
    """
    path = _cache_path(system, prompt, schema)
    if use_cache and path.exists():
        _usage["cache"] += 1
        return schema.model_validate_json(path.read_text(encoding="utf-8"))

    now = clock()
    ready = [m for m in _models() if _breaker_until.get(m, 0) <= now]
    if not ready:
        raise LLMUnavailableError("All models are paused by the circuit breaker after repeated failures")

    last_error: Optional[LLMError] = None
    for model in ready:
        try:
            result = _call_model(model, system, prompt, schema, sleep)
        except LLMUnavailableError as exc:
            _trip(model, clock(), str(exc))
            last_error = exc
            continue
        _breaker_until.pop(model, None)  # it works again: close the breaker
        _usage[model] += 1
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result
    raise last_error or LLMUnavailableError("No model configured")
