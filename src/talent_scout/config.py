"""Runtime settings loaded from the environment (.env supported)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

# Environment variables each LangChain provider reads its API key from; the first is named in errors.
_PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _missing_key_env(model: str) -> str | None:
    """The API-key variable a 'provider:model' spec needs but does not have, or None."""
    names = _PROVIDER_KEY_ENV.get(model.split(":", 1)[0].strip().lower())
    if names and not any(os.getenv(name, "").strip() for name in names):
        return names[0]
    return None


def _int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _rate_or_none(name: str) -> float | None:
    """A non-negative rate from the environment; empty or 0 means 'no limit'."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0 or value != value:  # negative or NaN
        raise ConfigError(f"{name} must be 0 (no limit) or a positive number, got {raw!r}")
    return value or None


THINKING_LEVELS = ("minimal", "low", "medium", "high")


def _thinking_level(name: str) -> str | None:
    """Gemini reasoning depth; empty means the model's own default."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return None
    if raw not in THINKING_LEVELS:
        raise ConfigError(f"{name} must be one of {', '.join(THINKING_LEVELS)}, or empty, got {raw!r}")
    return raw


def _fx(raw: str) -> tuple[dict[str, float], str | None]:
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"SCOUT_FX_RATES is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("SCOUT_FX_RATES must be a JSON object")
    as_of = data.pop("as_of", None)
    rates: dict[str, float] = {}
    for key, value in data.items():
        parts = key.upper().split("_")
        if len(parts) != 2 or not all(len(p) == 3 for p in parts):
            raise ConfigError(f"SCOUT_FX_RATES key {key!r} must look like 'INR_USD'")
        try:
            rate = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"SCOUT_FX_RATES[{key}] must be numeric") from exc
        if rate <= 0:
            raise ConfigError(f"SCOUT_FX_RATES[{key}] must be positive")
        rates[key.upper()] = rate
    return rates, (str(as_of) if as_of else None)


@dataclass(frozen=True)
class Settings:
    model: str
    fallback_model: str | None
    adzuna_app_id: str
    adzuna_app_key: str
    min_postings: int = 25
    max_postings: int = 300
    batch_size: int = 40
    max_retries: int = 2
    max_clarify_rounds: int = 2
    max_tool_calls: int = 4
    store_path: Path = Path(".scout/store.sqlite")
    fx_rates: dict[str, float] = field(default_factory=dict)
    fx_as_of: str | None = None
    llm_requests_per_minute: float | None = None
    max_output_tokens: int = 8192
    thinking_level: str | None = None

    @classmethod
    def from_env(cls, *, require_keys: bool = True) -> "Settings":
        load_dotenv(find_dotenv(usecwd=True))  # the .env in the folder `scout` is run from
        model = os.getenv("SCOUT_MODEL", "").strip()
        fallback_model = os.getenv("SCOUT_FALLBACK_MODEL", "").strip() or None
        app_id = os.getenv("ADZUNA_APP_ID", "").strip()
        app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
        if require_keys:
            missing = [
                name
                for name, value in (
                    ("SCOUT_MODEL", model),
                    ("ADZUNA_APP_ID", app_id),
                    ("ADZUNA_APP_KEY", app_key),
                )
                if not value
            ]
            if missing:
                raise ConfigError(
                    "Missing required settings: " + ", ".join(missing) + ". Copy .env.example to .env and fill them in."
                )
            for name, spec in (("SCOUT_MODEL", model), ("SCOUT_FALLBACK_MODEL", fallback_model)):
                if not spec:
                    continue
                if ":" not in spec:
                    raise ConfigError(f"{name} must look like '<provider>:<model>', e.g. google_genai:gemini-3.6-flash")
                key_env = _missing_key_env(spec)
                if key_env:
                    raise ConfigError(f"{key_env} is empty, but {name}={spec} needs it. Add the key to .env.")
        fx_rates, fx_as_of = _fx(os.getenv("SCOUT_FX_RATES", ""))
        batch_size = _int("SCOUT_BATCH_SIZE", 40, minimum=1)
        return cls(
            model=model,
            fallback_model=fallback_model,
            adzuna_app_id=app_id,
            adzuna_app_key=app_key,
            min_postings=_int("SCOUT_MIN_POSTINGS", 25, minimum=1),
            max_postings=_int("SCOUT_MAX_POSTINGS", 300, minimum=batch_size),
            batch_size=batch_size,
            max_retries=_int("SCOUT_MAX_RETRIES", 2),
            max_clarify_rounds=_int("SCOUT_MAX_CLARIFY_ROUNDS", 2),
            max_tool_calls=_int("SCOUT_MAX_TOOL_CALLS", 4, minimum=1),
            llm_requests_per_minute=_rate_or_none("SCOUT_LLM_RPM"),
            max_output_tokens=_int("SCOUT_MAX_OUTPUT_TOKENS", 8192, minimum=256),
            thinking_level=_thinking_level("SCOUT_THINKING_LEVEL"),
            store_path=Path(os.getenv("SCOUT_STORE_PATH", ".scout/store.sqlite")),
            fx_rates=fx_rates,
            fx_as_of=fx_as_of,
        )
