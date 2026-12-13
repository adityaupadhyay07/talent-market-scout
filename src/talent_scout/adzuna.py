"""Adzuna jobs API client with timeouts, retries and rate-limit backoff."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx

from .schemas import ADZUNA_COUNTRIES, Posting

log = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50  # Adzuna maximum
MAX_PAGES_PER_CALL = 4


class JobsAPIError(RuntimeError):
    """A jobs API failure that should be reported, not crash the run."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class SearchResult:
    postings: list[Posting]
    total_available: int | None
    pages_fetched: int
    errors: list[str] = field(default_factory=list)


class JobsClient(Protocol):
    def search(
        self,
        *,
        country_code: str,
        what: str,
        where: str | None,
        max_days_old: int,
        pages: int,
    ) -> SearchResult: ...


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def parse_posting(raw: dict[str, Any], *, country_code: str, query: str) -> Posting | None:
    """Convert one Adzuna result to a Posting; returns None for unusable records."""
    posting_id = raw.get("id")
    title = (raw.get("title") or "").strip()
    if not posting_id or not title:
        return None
    company = (raw.get("company") or {}).get("display_name")
    location = (raw.get("location") or {}).get("display_name")
    predicted = str(raw.get("salary_is_predicted", "0")).strip() in {"1", "true", "True"}
    return Posting(
        id=str(posting_id),
        title=title,
        company=company.strip() if isinstance(company, str) and company.strip() else None,
        location=location.strip() if isinstance(location, str) and location.strip() else None,
        description=(raw.get("description") or "").strip(),
        created=_parse_dt(raw.get("created")),
        url=raw.get("redirect_url"),
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=predicted,
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=(raw.get("category") or {}).get("label"),
        country_code=country_code,
        found_by_query=query,
    )


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        timeout_s: float = 15.0,
        max_attempts: int = 4,
        min_interval_s: float = 1.1,
        http: httpx.Client | None = None,
    ) -> None:
        if not app_id or not app_key:
            raise ValueError("Adzuna app_id and app_key are required")
        self._params = {"app_id": app_id, "app_key": app_key}
        self._max_attempts = max_attempts
        self._min_interval_s = min_interval_s
        self._last_call = 0.0
        self._throttle_lock = threading.Lock()  # one client may serve several web visitors at once
        self._http = http or httpx.Client(timeout=httpx.Timeout(timeout_s), headers={"Accept": "application/json"})

    def close(self) -> None:
        self._http.close()

    def _throttle(self) -> None:
        with self._throttle_lock:
            wait = self._min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(1, self._max_attempts + 1):
            self._throttle()
            try:
                response = self._http.get(url, params={**self._params, **params})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"network error: {type(exc).__name__}"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise JobsAPIError("jobs API returned non-JSON body", retryable=False) from exc
                if response.status_code in (401, 403):
                    raise JobsAPIError(
                        f"jobs API rejected credentials (HTTP {response.status_code})", retryable=False
                    )
                if response.status_code == 400:
                    raise JobsAPIError(f"jobs API rejected the query (HTTP 400): {response.text[:200]}", retryable=False)
                if response.status_code == 404:
                    return {"count": 0, "results": []}
                last_error = f"HTTP {response.status_code}"
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        time.sleep(min(int(retry_after), 30))
                        continue
                elif response.status_code < 500:
                    raise JobsAPIError(f"jobs API error {last_error}", retryable=False)
            if attempt < self._max_attempts:
                delay = min(2 ** attempt, 20) + random.uniform(0, 0.5)
                log.warning("Adzuna %s; retry %d/%d in %.1fs", last_error, attempt, self._max_attempts - 1, delay)
                time.sleep(delay)
        raise JobsAPIError(f"jobs API failed after {self._max_attempts} attempts: {last_error}", retryable=True)

    def search(
        self,
        *,
        country_code: str,
        what: str,
        where: str | None,
        max_days_old: int,
        pages: int,
    ) -> SearchResult:
        country = country_code.lower()
        if country not in ADZUNA_COUNTRIES:
            raise JobsAPIError(f"country {country_code!r} is not served by the jobs API", retryable=False)
        pages = max(1, min(pages, MAX_PAGES_PER_CALL))
        params: dict[str, Any] = {
            "what": what,
            "results_per_page": RESULTS_PER_PAGE,
            "max_days_old": max(1, min(max_days_old, 120)),
            "sort_by": "date",
        }
        if where:
            params["where"] = where
        # No what_exclude: Adzuna applies it word by word to the whole ad, so excluding "Data Engineer" would
        # drop every posting that mentions "data". Exclusions are applied to titles locally instead.

        postings: list[Posting] = []
        total: int | None = None
        errors: list[str] = []
        fetched = 0
        for page in range(1, pages + 1):
            try:
                data = self._get(f"{BASE_URL}/{country}/search/{page}", params)
            except JobsAPIError as exc:
                if page == 1:
                    raise
                errors.append(f"page {page}: {exc}")
                break
            fetched += 1
            if total is None and isinstance(data.get("count"), int):
                total = data["count"]
            results = data.get("results") or []
            for raw in results:
                posting = parse_posting(raw, country_code=country, query=what)
                if posting:
                    postings.append(posting)
            if len(results) < RESULTS_PER_PAGE:
                break
        return SearchResult(postings=postings, total_available=total, pages_fetched=fetched, errors=errors)
