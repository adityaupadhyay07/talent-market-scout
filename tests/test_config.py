from __future__ import annotations

import pytest

from talent_scout import config
from talent_scout.config import ConfigError, Settings

BASE = {
    "SCOUT_MODEL": "anthropic:claude-sonnet-5-5",
    "ADZUNA_APP_ID": "test-id",
    "ADZUNA_APP_KEY": "test-key",
    "ANTHROPIC_API_KEY": "test-anthropic-key",
}
CLEARED = [
    *BASE, "SCOUT_FALLBACK_MODEL", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
    "SCOUT_LLM_RPM", "SCOUT_MAX_OUTPUT_TOKENS", "SCOUT_THINKING_LEVEL",
]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: False)  # never read a developer's real .env
    for name in CLEARED:
        monkeypatch.delenv(name, raising=False)
    for name, value in BASE.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_complete_settings_load(env):
    settings = Settings.from_env()
    assert settings.model == "anthropic:claude-sonnet-5-5"
    assert settings.fallback_model is None


def test_missing_provider_key_fails_fast(env):
    env.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        Settings.from_env()


def test_fallback_model_key_is_checked(env):
    env.setenv("SCOUT_FALLBACK_MODEL", "openai:fallback-model")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        Settings.from_env()


def test_gemini_key_alias_is_accepted(env):
    env.setenv("SCOUT_MODEL", "google_genai:primary-model")
    env.setenv("GEMINI_API_KEY", "test-gemini-key")
    assert Settings.from_env().model == "google_genai:primary-model"


def test_malformed_fallback_spec_is_rejected(env):
    env.setenv("SCOUT_FALLBACK_MODEL", "claude-haiku-5-5")
    with pytest.raises(ConfigError, match="SCOUT_FALLBACK_MODEL"):
        Settings.from_env()


def test_missing_adzuna_keys_are_named(env):
    env.delenv("ADZUNA_APP_KEY")
    with pytest.raises(ConfigError, match="ADZUNA_APP_KEY"):
        Settings.from_env()


def test_keys_not_required_for_graph_command(env):
    for name in BASE:
        env.delenv(name)
    assert Settings.from_env(require_keys=False).model == ""


def test_throttle_and_output_cap_are_read(env):
    env.setenv("SCOUT_LLM_RPM", "5")
    env.setenv("SCOUT_MAX_OUTPUT_TOKENS", "32768")
    settings = Settings.from_env()
    assert settings.llm_requests_per_minute == 5.0
    assert settings.max_output_tokens == 32768


@pytest.mark.parametrize("raw,expected", [("", None), ("0", None), ("7.5", 7.5)])
def test_empty_or_zero_rpm_means_no_throttle(env, raw, expected):
    env.setenv("SCOUT_LLM_RPM", raw)
    assert Settings.from_env().llm_requests_per_minute == expected


@pytest.mark.parametrize("raw", ["-1", "fast", "nan"])
def test_bad_rpm_is_rejected(env, raw):
    env.setenv("SCOUT_LLM_RPM", raw)
    with pytest.raises(ConfigError, match="SCOUT_LLM_RPM"):
        Settings.from_env()


def test_tiny_output_cap_is_rejected(env):
    env.setenv("SCOUT_MAX_OUTPUT_TOKENS", "100")
    with pytest.raises(ConfigError, match="SCOUT_MAX_OUTPUT_TOKENS"):
        Settings.from_env()


@pytest.mark.parametrize("raw,expected", [("", None), ("low", "low"), (" HIGH ", "high"), ("minimal", "minimal")])
def test_thinking_level(env, raw, expected):
    env.setenv("SCOUT_THINKING_LEVEL", raw)
    assert Settings.from_env().thinking_level == expected


def test_bad_thinking_level_is_rejected(env):
    env.setenv("SCOUT_THINKING_LEVEL", "turbo")
    with pytest.raises(ConfigError, match="SCOUT_THINKING_LEVEL"):
        Settings.from_env()
