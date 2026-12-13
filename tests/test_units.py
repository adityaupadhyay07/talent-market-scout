from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from talent_scout.adzuna import AdzunaClient, JobsAPIError, parse_posting
from talent_scout.normalize import (
    annual_pay,
    canonical_skill,
    dedupe,
    exclusion_phrases,
    infer_period,
    skills_for_posting,
    title_excluded,
    title_matches,
)
from talent_scout.schemas import Fact, Posting, SearchPlan, StatedPay
from talent_scout.stats import aggregate, numbers_in, statement_is_grounded


def _p(i: str, **kw) -> Posting:
    base = dict(id=i, title="Data Analyst", company="Acme Pvt Ltd", location="Bangalore", country_code="in")
    return Posting(**{**base, **kw})


# ---------------- skills ---------------- #
@pytest.mark.parametrize(
    "raw,expected",
    [("Postgres", "PostgreSQL"), ("postgresql", "PostgreSQL"), ("MS Excel", "Excel"), ("k8s", "Kubernetes"),
     ("PowerBI", "Power BI"), ("node.js", "Node.js"), ("team player", None), ("", None), ("Looker Studio", "Looker Studio")],
)
def test_canonical_skill(raw, expected):
    assert canonical_skill(raw) == expected


def test_skills_counted_once_per_posting():
    assert skills_for_posting(["Postgres", "PostgreSQL", "postgres", "SQL"]) == {"PostgreSQL", "SQL"}


# ---------------- titles & dedupe ---------------- #
def test_title_matching():
    assert title_matches("Senior Data Analyst - Payments", ["Data Analyst"])
    assert title_matches("Analyst, Data & Insights", ["Data Analyst"])
    assert not title_matches("Data Engineer", ["Data Analyst"])
    assert title_matches("Software Engineers", ["Senior Software Engineer"])


def test_dedupe_keeps_distinct_openings_and_drops_reposts():
    now = datetime.now(timezone.utc)
    a = _p("1", description="Role A details", created=now)
    repost = _p("2", company="ACME Private Limited", description="Role A details", created=now - timedelta(days=3))
    other_opening = _p("3", description="Role B different team", created=now)
    same_id = _p("1", description="Role A details", created=now)
    kept, dropped = dedupe([a, repost, other_opening, same_id])
    assert {p.id for p in kept} == {"1", "3"}
    assert dropped == 2


# ---------------- pay ---------------- #
def test_infer_period():
    assert infer_period(45, "USD") == "hour"
    assert infer_period(6_000, "USD") == "month"
    assert infer_period(95_000, "USD") == "year"
    assert infer_period(80_000, "INR") == "month"
    assert infer_period(1_200_000, "INR") == "year"


def test_predicted_salary_is_never_used():
    p = _p("1", salary_min=900_000, salary_max=1_100_000, salary_is_predicted=True)
    assert annual_pay(p, None, market_currency="INR", target_currency="INR", fx_rates={}) is None


def test_stated_hourly_pay_is_annualized():
    p = _p("1", country_code="us")
    pay = annual_pay(p, StatedPay(min=40, max=50, period="hour", currency="USD"),
                     market_currency="USD", target_currency="USD", fx_rates={})
    assert pay.value == pytest.approx(45 * 2080)
    assert not pay.period_inferred


def test_fx_conversion_and_missing_rate():
    p = _p("1", salary_min=1_000_000, salary_max=1_000_000)
    assert annual_pay(p, None, market_currency="INR", target_currency="USD", fx_rates={}) is None
    pay = annual_pay(p, None, market_currency="INR", target_currency="USD", fx_rates={"INR_USD": 0.012})
    assert pay.value == pytest.approx(12_000)


# ---------------- grounding ---------------- #
def test_numbers_in_parses_units():
    assert numbers_in("INR 1,200,000 and 12 lakh and 45.5% and 1.2M") == [1_200_000, 1_200_000, 45.5, 1_200_000]


def test_statement_grounding():
    fact = Fact(id="f", category="demand", text="", numbers=[120, 35.5], posting_count=120,
                confidence="High", confidence_reason="")
    assert statement_is_grounded("120 postings, 35.5% recent, top 5 employers", [fact])
    assert not statement_is_grounded("130 postings", [fact])


# ---------------- aggregation ---------------- #
def test_aggregate_empty_is_safe():
    agg = aggregate(postings=[], extractions={}, role="X", market_currency="INR", target_currency="INR",
                    fx_rates={}, fx_as_of=None, total_available=None)
    assert agg.salary_band is None
    assert agg.outlook.rating == "Not enough data"
    assert agg.stats["demand"]["relevant_postings"] == 0


def test_aggregate_pay_quartiles():
    now = datetime.now(timezone.utc)
    postings = [
        _p(str(i), description=f"d{i}", created=now, salary_min=v, salary_max=v)
        for i, v in enumerate([1_000_000, 1_200_000, 1_400_000, 1_600_000, 1_800_000])
    ]
    agg = aggregate(postings=postings, extractions={}, role="Data Analyst", market_currency="INR",
                    target_currency="INR", fx_rates={}, fx_as_of=None, total_available=50)
    band = agg.salary_band
    assert (band.low, band.median, band.high) == (1_200_000, 1_400_000, 1_600_000)
    assert agg.stats["compensation"]["disclosure_share_pct"] == 100.0


def test_search_plan_rejects_unsupported_country():
    with pytest.raises(ValueError):
        SearchPlan(title_variants=["X"], where="Y", country_code="zz")


# ---------------- Adzuna client ---------------- #
def _client(handler) -> AdzunaClient:
    return AdzunaClient("id", "key", http=httpx.Client(transport=httpx.MockTransport(handler)), min_interval_s=0)


def test_adzuna_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("talent_scout.adzuna.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429)
        if calls["n"] == 2:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"count": 1, "results": [
            {"id": 7, "title": "Data Analyst", "company": {"display_name": "Acme"}, "created": "2026-12-01T10:00:00Z",
             "salary_min": 100, "salary_is_predicted": "1"}]})

    result = _client(handler).search(country_code="in", what="Data Analyst", where="Bangalore", max_days_old=30, pages=1)
    assert calls["n"] == 3
    assert result.total_available == 1
    assert result.postings[0].salary_is_predicted is True


def test_adzuna_auth_error_is_not_retried(monkeypatch):
    monkeypatch.setattr("talent_scout.adzuna.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401)

    with pytest.raises(JobsAPIError) as err:
        _client(handler).search(country_code="us", what="x", where=None, max_days_old=30, pages=1)
    assert not err.value.retryable and calls["n"] == 1


def test_parse_posting_skips_incomplete():
    assert parse_posting({"title": "No id"}, country_code="us", query="q") is None
    assert parse_posting({"id": 1, "title": ""}, country_code="us", query="q") is None


# ---------------- exclusions ---------------- #
def test_exclusions_never_remove_the_role_being_searched():
    phrases = exclusion_phrases(["Data Engineer", "Data Scientist", "Software Engineer"], ["Data Analyst", "BI Analyst"])
    assert len(phrases) == 3
    assert title_excluded("Senior Data Engineer", phrases)
    assert not title_excluded("Data Analyst", phrases)
    assert not title_excluded("Data Analyst - Engineering Team", phrases)


def test_exclusions_that_match_the_target_title_are_dropped():
    phrases = exclusion_phrases(["Engineer", "civil", "Engineers", ""], ["Software Engineer"])
    assert phrases == [frozenset({"civil"})]
    assert title_excluded("Civil Engineer", phrases)
    assert not title_excluded("Software Engineer II", phrases)


def test_jobs_api_requests_never_carry_exclusions():
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json={"count": 0, "results": []})

    client = AdzunaClient("ID", "KEY", http=httpx.Client(transport=httpx.MockTransport(handler)), min_interval_s=0)
    client.search(country_code="in", what="Data Analyst", where="Bangalore", max_days_old=30, pages=1)
    assert seen and all("what_exclude" not in str(url) for url in seen)
