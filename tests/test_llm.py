"""Tests for the Gemini helper's circuit breaker (no real AI calls).

The real model call is replaced by a fake, and time by a fake clock, so we can
"jump 5 minutes ahead" instantly.
"""
import pytest
from pydantic import BaseModel

import screener.llm as llm
from screener.llm import LLMRequestError, LLMUnavailableError, generate_structured


class Answer(BaseModel):
    text: str


class FakeWorld:
    """Fake models: `down` lists models that are out of quota."""

    def __init__(self, down=(), bad_key=False):
        self.down, self.bad_key = set(down), bad_key
        self.calls: list[str] = []
        self.now = 1000.0

    def call_model(self, model, system, prompt, schema, sleep):
        self.calls.append(model)
        if self.bad_key:
            raise LLMRequestError("Gemini rejected the API key (HTTP 401)")
        if model in self.down:
            raise LLMUnavailableError(f"{model} unavailable after 3 attempts (HTTP 429)")
        return Answer(text=f"from {model}")

    def ask(self):
        return generate_structured("s", "p", Answer, use_cache=False, clock=lambda: self.now)


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "main")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(llm, "_breaker_until", {})
    llm.reset_usage()

    def make(**kwargs):
        w = FakeWorld(**kwargs)
        monkeypatch.setattr(llm, "_call_model", w.call_model)
        return w

    return make


def test_healthy_main_model_is_used(world):
    w = world()
    assert w.ask().text == "from main"
    assert llm.usage_summary()["calls_by_model"] == {"main": 1}


def test_breaker_trips_and_skips_main_model(world):
    w = world(down={"main"})
    assert w.ask().text == "from backup"  # tries main, fails, falls back, trips
    assert w.ask().text == "from backup"
    assert w.ask().text == "from backup"
    # Main was tried only ONCE, not three times: no more wasted retries.
    assert w.calls == ["main", "backup", "backup", "backup"]
    assert len(llm.usage_summary()["breaker_events"]) == 1


def test_main_model_is_retried_after_cooldown(world):
    w = world(down={"main"})
    w.ask()  # trips the breaker
    w.down.clear()  # main recovers
    w.now += llm.BREAKER_COOLDOWN_SECONDS - 1
    assert w.ask().text == "from backup"  # still paused
    w.now += 2  # cooldown over
    assert w.ask().text == "from main"  # tried again, and it works
    assert w.ask().text == "from main"  # breaker closed


def test_all_models_paused_fails_fast(world):
    w = world(down={"main", "backup"})
    with pytest.raises(LLMUnavailableError):
        w.ask()  # both fail and both trip
    calls_before = len(w.calls)
    with pytest.raises(LLMUnavailableError, match="paused by the circuit breaker"):
        w.ask()
    assert len(w.calls) == calls_before  # no waiting, no calls


def test_bad_key_does_not_trip_and_stops_immediately(world):
    w = world(bad_key=True)
    with pytest.raises(LLMRequestError):
        w.ask()
    assert w.calls == ["main"]  # no fallback: a bad key will not fix itself
    assert llm._breaker_until == {}
