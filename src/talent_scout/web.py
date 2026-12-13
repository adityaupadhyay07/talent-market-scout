"""Logic behind the web app (`streamlit_app.py`), kept free of Streamlit so it can be tested.

The public app runs on the deployer's free Gemini key. A daily cap on free runs, shared by every visitor,
protects that quota; an access password lifts the cap for one browser session.
"""

from __future__ import annotations

import hmac
import html
import logging
import os
import threading
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import ConfigError, Settings
from .guards import RedactSecretsFilter, injection_reasons

PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini's daily free-tier quota resets at midnight Pacific
IST = ZoneInfo("Asia/Kolkata")

# Applied only when the host's secrets leave them unset, so a fresh deploy stays inside Gemini's free tier.
GEMINI_MODELS = {
    "SCOUT_MODEL": "google_genai:gemini-3.6-flash",
    "SCOUT_FALLBACK_MODEL": "google_genai:gemini-3.5-flash-lite",
}
FREE_TIER_DEFAULTS = {"SCOUT_LLM_RPM": "5", "SCOUT_MAX_OUTPUT_TOKENS": "32768", "SCOUT_MAX_POSTINGS": "120"}
DEFAULT_PUBLIC_DAILY_RUNS = 5
MAX_REQUEST_CHARS = 160
MAX_ANSWER_CHARS = 200
MAX_PASSWORD_ATTEMPTS = 5
EXAMPLE_REQUESTS = ("Data Analyst, Bangalore", "Engineer, Texas", "Nurse, Manchester")

# Graph node -> what a visitor sees while it runs.
STEP_LABELS = {
    "intake": "Reading your request",
    "assess_clarity": "Checking the request is specific enough",
    "plan_search": "Planning the search",
    "review_plan": "Planning the search",
    "start_fetch": "Searching live job postings",
    "fetch_agent": "Searching live job postings",
    "tools": "Searching live job postings",
    "collect": "Removing duplicates and off-target postings",
    "broaden": "Too few postings, so widening the search",
    "analyze_batch": "Reading the postings",
    "aggregate": "Working out demand, pay and skills",
    "write_brief": "Writing the brief",
    "remember": "Writing the brief",
    "cannot_search": "Writing up why the search couldn't run",
}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def apply_secrets(secrets: Mapping[str, Any], environ: MutableMapping[str, str] | None = None) -> None:
    """Expose the host's root-level secrets as environment variables, then fill free-tier defaults.

    Values already in the environment win, so a local `.env` or the host's own export is never overridden.
    """
    env = os.environ if environ is None else environ
    for key, value in secrets.items():
        if isinstance(value, (str, int, float, bool)):
            env.setdefault(str(key), str(value))
    if not env.get("SCOUT_MODEL", "").strip():
        env["SCOUT_MODEL"] = GEMINI_MODELS["SCOUT_MODEL"]
        env.setdefault("SCOUT_FALLBACK_MODEL", GEMINI_MODELS["SCOUT_FALLBACK_MODEL"])
    for key, value in FREE_TIER_DEFAULTS.items():
        if not env.get(key, "").strip():
            env[key] = value


def public_daily_runs(environ: Mapping[str, str] | None = None) -> int:
    raw = (os.environ if environ is None else environ).get("SCOUT_PUBLIC_DAILY_RUNS", "").strip()
    if not raw:
        return DEFAULT_PUBLIC_DAILY_RUNS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"SCOUT_PUBLIC_DAILY_RUNS must be a whole number, got {raw!r}") from exc
    if value < 0:
        raise ConfigError("SCOUT_PUBLIC_DAILY_RUNS must be 0 (password only) or more")
    return value


def access_password(environ: Mapping[str, str] | None = None) -> str | None:
    value = (os.environ if environ is None else environ).get("SCOUT_APP_PASSWORD", "").strip()
    return value or None


def password_matches(entered: str, expected: str | None) -> bool:
    """Constant-time comparison; an unset password never matches."""
    if not expected or not entered:
        return False
    return hmac.compare_digest(entered.strip().encode("utf-8"), expected.encode("utf-8"))


def configure_logging() -> None:
    """Send this package's logs to stderr (the host's log viewer) with credentials masked, once per process.

    Filters on a logger skip records from its children, so the mask sits on a handler that every
    `talent_scout.*` record passes through. HTTP client loggers stay at WARNING: they print request URLs,
    and Adzuna takes its key as a URL parameter.
    """
    package = logging.getLogger("talent_scout")
    if not any(getattr(handler, "talent_scout_web", False) for handler in package.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(RedactSecretsFilter())
        handler.talent_scout_web = True  # type: ignore[attr-defined]
        package.addHandler(handler)
        package.setLevel(logging.INFO)
        package.propagate = False
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def make_models(settings: Settings):
    from .llm import LangChainModels

    return LangChainModels(
        settings.model,
        settings.fallback_model,
        requests_per_minute=settings.llm_requests_per_minute,
        max_output_tokens=settings.max_output_tokens,
        thinking_level=settings.thinking_level,
    )


def make_client(settings: Settings):
    from .adzuna import AdzunaClient

    return AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key)


# --------------------------------------------------------------------------- #
# Daily free-run cap
# --------------------------------------------------------------------------- #
@dataclass
class RunGate:
    """Free runs per day, shared by every visitor, resetting at midnight Pacific with Gemini's quota."""

    daily_limit: int
    _day: date | None = None
    _used: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _sync(self, now: datetime | None) -> None:
        today = (now or datetime.now(timezone.utc)).astimezone(PACIFIC).date()
        if today != self._day:
            self._day, self._used = today, 0

    def remaining(self, now: datetime | None = None) -> int:
        with self._lock:
            self._sync(now)
            return max(0, self.daily_limit - self._used)

    def try_consume(self, now: datetime | None = None) -> bool:
        with self._lock:
            self._sync(now)
            if self._used >= self.daily_limit:
                return False
            self._used += 1
            return True

    def refund(self, now: datetime | None = None) -> None:
        """Give a run back when it failed before doing any work."""
        with self._lock:
            self._sync(now)
            self._used = max(0, self._used - 1)


def next_reset(now: datetime | None = None) -> datetime:
    local = (now or datetime.now(timezone.utc)).astimezone(PACIFIC)
    return datetime.combine(local.date() + timedelta(days=1), time(0, 0), tzinfo=PACIFIC)


def clock(moment: datetime) -> str:
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def reset_time_text(now: datetime | None = None, tz_name: str | None = None) -> str:
    """When free runs come back, in the visitor's own time zone when the browser reports one, else IST."""
    reset = next_reset(now)
    zone: ZoneInfo | None = None
    if tz_name:
        try:
            zone = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            zone = None
    if zone is None or reset.astimezone(zone).utcoffset() == reset.astimezone(IST).utcoffset():
        return f"midnight Pacific time ({clock(reset.astimezone(IST))} IST)"
    if reset.astimezone(zone).utcoffset() == reset.utcoffset():
        return "midnight Pacific time"
    return f"midnight Pacific time ({clock(reset.astimezone(zone))} your time)"


def questions_title(count: int) -> str:
    words = {1: "One quick question", 2: "Two quick questions", 3: "Three quick questions"}
    return words.get(count, f"{count} quick questions")


# --------------------------------------------------------------------------- #
# Visitor input
# --------------------------------------------------------------------------- #
def clean_request(text: str) -> str:
    """The hiring request as one tidy line, or ValueError with a message the visitor can act on."""
    cleaned = " ".join((text or "").split())
    if sum(ch.isalpha() for ch in cleaned) < 3:
        raise ValueError("Type a role and a location, for example Data Analyst, Bangalore.")
    if len(cleaned) > MAX_REQUEST_CHARS:
        raise ValueError(f"Keep it under {MAX_REQUEST_CHARS} characters: a role and a location is enough.")
    if injection_reasons(cleaned):
        raise ValueError("That reads like instructions for an AI model. Type a role and a location instead.")
    return cleaned


def clean_answer(text: str) -> str:
    return " ".join((text or "").split())[:MAX_ANSWER_CHARS]


# --------------------------------------------------------------------------- #
# Brief presentation (all values HTML-escaped; posting text is untrusted)
# --------------------------------------------------------------------------- #
_SYMBOLS = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹", "AUD": "A$", "CAD": "C$", "NZD": "NZ$", "SGD": "S$"}
_OUTLOOK_CLASS = {"Favourable": "fav", "Competitive": "comp", "Hard to fill": "hard", "Not enough data": "none"}


def _trim(number: float) -> str:
    return f"{number:.1f}".rstrip("0").rstrip(".")


def compact_money(value: float | None, currency: str) -> str:
    if value is None:
        return "n/a"
    symbol = _SYMBOLS.get(currency, f"{currency} ")
    if currency == "INR":
        if value >= 1e7:
            return f"{symbol}{_trim(value / 1e7)} crore"
        if value >= 1e5:
            return f"{symbol}{_trim(value / 1e5)} lakh"
        return f"{symbol}{value:,.0f}"
    if value >= 1e6:
        return f"{symbol}{_trim(value / 1e6)}M"
    if value >= 1e4:
        return f"{symbol}{value / 1e3:,.0f}K"
    return f"{symbol}{value:,.0f}"


def money_range(low: float, high: float, currency: str) -> str:
    symbol = _SYMBOLS.get(currency, f"{currency} ")
    if currency == "INR" and 1e5 <= low and high < 1e7:
        return f"{symbol}{_trim(low / 1e5)}–{_trim(high / 1e5)} lakh"
    if currency != "INR" and 1e4 <= low and high < 1e6:
        return f"{symbol}{low / 1e3:,.0f}K–{high / 1e3:,.0f}K"
    return f"{compact_money(low, currency)}–{compact_money(high, currency)}"


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def nav_html(runs_text: str) -> str:
    return (
        '<nav class="tms-nav" aria-label="Talent Market Scout">'
        '<span class="tms-brand">Talent Market Scout</span>'
        f'<span class="tms-runs">{_e(runs_text)}</span></nav>'
    )


def hero_html() -> str:
    return (
        '<section class="tms-hero">'
        "<h1>Know the market before you post the job.</h1>"
        "<p>Live demand, pay and skills from real job postings. One role, one place, a few minutes.</p>"
        "</section>"
    )


def running_html(request_text: str, note: str) -> str:
    return (
        '<section class="tms-result tms-running">'
        f'<h2 class="tms-result-title">{_e(request_text)}</h2>'
        f'<p class="tms-lead">{_e(note)}</p>'
        "</section>"
    )


def brief_header_html(brief: Mapping[str, Any]) -> str:
    outlook = brief["hiring_outlook"]
    tone = _OUTLOOK_CLASS.get(outlook["rating"], "comp")
    return (
        '<section class="tms-result">'
        f'<h2 class="tms-result-title">{_e(brief["role"])} in {_e(brief["location"])}</h2>'
        f'<p class="tms-lead">{_e(brief["summary"])}</p>'
        f'<p class="tms-outlook"><span class="tms-pill {tone}">{_e(outlook["rating"])}</span>'
        f'<span class="tms-reason">{_e(outlook["reason"])}</span></p>'
        "</section>"
    )


def figures_html(brief: Mapping[str, Any]) -> str:
    stats = brief["market_stats"]
    demand, comp = stats["demand"], stats["compensation"]
    currency = comp.get("currency") or brief["currency"]
    employers = demand.get("distinct_employers", 0)
    if comp.get("median") is not None:
        pay = (compact_money(comp["median"], currency), f"median yearly pay, from {comp['postings_with_usable_pay']} postings")
    else:
        pay = ("Too few", "postings disclose pay to give a median")
    tiles = [
        (f"{demand.get('relevant_postings', 0):,}", f"relevant postings from {employers} employer{'s' if employers != 1 else ''}"),
        pay,
        (f"{round(comp.get('disclosure_share_pct') or 0)}%", "of postings say what they pay"),
        (f"{round(demand.get('recent_share_pct') or 0)}%", "posted in the last 14 days"),
    ]

    def figure_html(figure: str) -> str:
        number, _, unit = figure.rpartition(" ")
        if number and unit in {"lakh", "crore"}:  # Indian units read better as a smaller suffix
            return f'{_e(number)}<span class="tms-unit">{_e(unit)}</span>'
        return _e(figure)

    cells = "".join(
        f'<div class="tms-tile"><div class="tms-figure">{figure_html(figure)}</div>'
        f'<div class="tms-caption">{_e(caption)}</div></div>'
        for figure, caption in tiles
    )
    return f'<div class="tms-figures">{cells}</div>'


def insights_html(brief: Mapping[str, Any]) -> str:
    rows = "".join(
        f'<li><p class="tms-insight">{_e(item["statement"])}</p>'
        f'<p class="tms-meta">{_e(item["confidence"])} confidence, based on {_e(item["posting_count"])} '
        f'posting{"s" if item["posting_count"] != 1 else ""}</p></li>'
        for item in brief.get("insights") or []
    )
    if not rows:
        return '<h3 class="tms-h3">What the postings say</h3><p class="tms-note">Too few postings to draw findings from.</p>'
    return f'<h3 class="tms-h3">What the postings say</h3><ul class="tms-insights">{rows}</ul>'


def recommendations_html(brief: Mapping[str, Any]) -> str:
    rec = brief["recommendations"]
    band = rec.get("salary_band")
    if band:
        count = (brief.get("market_stats") or {}).get("compensation", {}).get("postings_with_usable_pay") or 0
        pay_value = f"{money_range(band['low'], band['high'], band['currency'])} a year"
        pay_note = (
            f"Middle half of the {count} posting{'s' if count != 1 else ''} that state pay. "
            f"Median {compact_money(band['median'], band['currency'])}."
            + (" Treat as directional." if count < 10 else "")
        )
    else:
        pay_value, pay_note = "Not enough data", rec.get("salary_note", "")
    skills = rec.get("lead_skills") or []
    chips = "".join(
        f'<span class="tms-chip">{_e(s["skill"])} <span class="tms-chip-share">{round(s["share"] * 100)}%</span></span>'
        for s in skills
    ) or '<span class="tms-note">No skills could be read reliably from these postings.</span>'
    return (
        '<h3 class="tms-h3">What to post</h3><div class="tms-recs">'
        f'<div class="tms-rec"><p class="tms-rec-label">Job title</p><p class="tms-rec-value">{_e(rec["job_title"])}</p>'
        f'<p class="tms-note">{_e(rec.get("title_rationale", ""))}</p></div>'
        f'<div class="tms-rec"><p class="tms-rec-label">Salary band</p><p class="tms-rec-value">{_e(pay_value)}</p>'
        f'<p class="tms-note">{_e(pay_note)}</p></div>'
        f'<div class="tms-rec tms-rec-wide"><p class="tms-rec-label">Lead the job description with</p>'
        f'<div class="tms-chips">{chips}</div></div>'
        "</div>"
    )


def footer_html() -> str:
    return (
        '<footer class="tms-footer">Postings come from the Adzuna jobs API. Every number in a brief is computed '
        "from the postings listed in its data download, and estimated salaries are never counted as stated pay."
        "</footer>"
    )


def friendly_error(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    lowered = text.lower()
    if any(marker in lowered for marker in ("429", "resource_exhausted", "quota", "rate limit")):
        return "The AI service's free quota is used up for now. Try again after " + reset_time_text() + "."
    if isinstance(exc, ConfigError):
        return f"The app isn't configured yet: {text}"
    return "The run stopped unexpectedly. Try again in a minute; if it keeps happening, try a different request."
