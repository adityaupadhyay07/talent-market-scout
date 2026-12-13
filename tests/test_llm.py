from __future__ import annotations

import pytest

pytest.importorskip("langchain_google_genai")

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402

from talent_scout.llm import LangChainModels  # noqa: E402

PRIMARY = "google_genai:gemini-3.6-flash"
FALLBACK = "google_genai:gemini-3.5-flash-lite"


@pytest.fixture(autouse=True)
def google_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")


def test_throttle_gives_each_model_its_own_budget():
    models = LangChainModels(PRIMARY, FALLBACK, requests_per_minute=6, max_output_tokens=32768)
    primary, fallback = models._primary.rate_limiter, models._fallback.rate_limiter
    assert isinstance(primary, InMemoryRateLimiter) and isinstance(fallback, InMemoryRateLimiter)
    assert primary is not fallback
    assert primary.requests_per_second == pytest.approx(0.1)
    assert models._primary.max_output_tokens == 32768
    assert "throttled to 6 requests/min" in models.name


def test_same_model_as_fallback_shares_one_budget():
    models = LangChainModels(PRIMARY, PRIMARY, requests_per_minute=5)
    assert models._primary.rate_limiter is models._fallback.rate_limiter


def test_no_throttle_unless_configured():
    models = LangChainModels(PRIMARY)
    assert models._primary.rate_limiter is None
    assert "throttled" not in models.name


def test_thinking_level_applies_to_gemini_models_only_when_set():
    models = LangChainModels(PRIMARY, FALLBACK, thinking_level="low")
    assert models._primary.reasoning_effort == "low"
    assert models._fallback.reasoning_effort == "low"
    assert "thinking level low" in models.name
    assert LangChainModels(PRIMARY)._primary.reasoning_effort is None
