from __future__ import annotations

import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.adzuna import JobsAPIError
from talent_scout.graph import build_graph
from talent_scout.schemas import MarketBrief
from talent_scout.stats import numbers_in

from conftest import FakeJobsClient, FakeModels


def _app(settings, *, models=None, client=None, store=None):
    return build_graph(
        models=models or FakeModels(),
        client=client or FakeJobsClient(),
        settings=settings,
        checkpointer=InMemorySaver(),
        store=store,
    )


def _cfg(thread: str, *, review: bool = False, user: str = "u1") -> dict:
    return {"configurable": {"thread_id": thread, "review_plan": review, "user_id": user}, "recursion_limit": 100}


def _brief(app, cfg) -> MarketBrief:
    values = app.get_state(cfg).values
    assert values.get("brief"), values.get("brief_markdown")
    return MarketBrief.model_validate(values["brief"])


def test_clear_request_goes_straight_through(settings):
    app = _app(settings)
    cfg = _cfg("clear")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    assert not app.get_state(cfg).interrupts
    brief = _brief(app, cfg)
    assert brief.run_notes.questions_and_answers == []
    assert brief.run_notes.fetch_attempts == 1
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    # Civil-titled postings are dropped by the model relevance check; duplicates by dedupe.
    assert all("(Civil)" not in e.title for e in brief.evidence)
    assert len({e.id for e in brief.evidence}) == len(brief.evidence)
    assert brief.recommendations.salary_band is not None
    band = brief.recommendations.salary_band
    assert band.low <= band.median <= band.high
    # Postgres and PostgreSQL are one skill.
    names = [s["skill"] for s in brief.market_stats["skills"]["top"]]
    assert "PostgreSQL" in names and "Postgres" not in names
    md = app.get_state(cfg).values["brief_markdown"]
    assert "Hiring outlook" in md and "Run notes" in md


def test_ambiguous_request_pauses_and_resumes(settings):
    app = _app(settings)
    cfg = _cfg("ambiguous")
    app.invoke({"request": {"raw_text": "Engineer, Texas"}}, cfg)
    pause = app.get_state(cfg).interrupts
    assert pause and pause[0].value["type"] == "clarification"
    assert len(pause[0].value["questions"]) == 2
    app.invoke(
        Command(resume={"Which kind of engineer?": "Software", "All of Texas or one metro?": "Austin"}), cfg
    )
    brief = _brief(app, cfg)
    assert [q.answer for q in brief.run_notes.questions_and_answers] == ["Software", "Austin"]
    assert brief.role == "Software Engineer"
    assert brief.country_code == "us"


def test_plan_review_pause_accepts_edits(settings):
    app = _app(settings)
    cfg = _cfg("review", review=True)
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    pause = app.get_state(cfg).interrupts[0].value
    assert pause["type"] == "plan_review"
    app.invoke(Command(resume={"title_variants": ["Data Analyst", "BI Analyst"], "max_days_old": 45}), cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.search_plan.max_days_old == 45
    assert "edited by user" in brief.run_notes.plan_review


def test_invalid_plan_edit_keeps_original(settings):
    app = _app(settings)
    cfg = _cfg("bad-edit", review=True)
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    app.invoke(Command(resume={"max_days_old": 9999}), cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.search_plan.max_days_old == 30
    assert any("rejected" in w for w in brief.run_notes.warnings)


def test_too_few_postings_broadens_at_most_twice(settings):
    client = FakeJobsClient(per_query=3)
    app = _app(settings, client=client)
    cfg = _cfg("niche")
    app.invoke({"request": {"raw_text": "Underwater Basket Weaver, Pune"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.fetch_attempts == 3
    assert any("Retry 1" in a for a in brief.run_notes.assumptions)
    assert any("Retry 2" in a for a in brief.run_notes.assumptions)
    assert any("directional" in w for w in brief.run_notes.warnings)
    assert all(i.confidence == "Low" for i in brief.insights)


def test_broadening_stops_once_enough(settings):
    client = FakeJobsClient(per_query=5, grow_on_broaden=True)
    app = _app(settings, client=client)
    cfg = _cfg("grow")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.fetch_attempts == 2


def test_large_volume_is_batched_in_parallel(settings):
    models = FakeModels()
    app = _app(settings, models=models, client=FakeJobsClient(per_query=150))
    cfg = _cfg("large")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.postings_analyzed > 200
    assert models.calls["BatchExtraction"] >= 6


def test_api_failure_does_not_crash(settings):
    client = FakeJobsClient(fail=JobsAPIError("jobs API rejected credentials (HTTP 401)", retryable=False))
    app = _app(settings, client=client)
    cfg = _cfg("api-down")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.postings_relevant == 0
    assert brief.run_notes.fetch_attempts == 1  # non-retryable: no pointless broadening
    assert any("non-retryable" in w for w in brief.run_notes.warnings)
    assert brief.recommendations.salary_band is None


def test_exclusions_filter_titles_without_emptying_the_search(settings):
    # The planning model asks to exclude a neighboring role that shares a word with the target ("Data").
    models = FakeModels(exclude_keywords=["Data Engineer", "Civil"])
    client = FakeJobsClient(per_query=30)
    app = _app(settings, models=models, client=client)
    cfg = _cfg("exclusions")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.postings_relevant > 0
    assert all("civil" not in e.title.lower() for e in brief.evidence)
    assert brief.run_notes.fetch_attempts == 1


def test_no_postings_gives_an_honest_brief_without_a_model_narrative(settings):
    models = FakeModels()
    app = _app(settings, models=models, client=FakeJobsClient(per_query=0))
    cfg = _cfg("empty")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.postings_relevant == 0
    assert brief.hiring_outlook.rating == "Not enough data"
    assert brief.summary.startswith("No relevant postings were found for Data Analyst in Bangalore")
    assert "BriefNarrative" not in models.calls
    assert "most common" not in brief.recommendations.title_rationale.lower()


def test_failed_batches_degrade_gracefully(settings):
    app = _app(settings, models=FakeModels(fail_batches=True))
    cfg = _cfg("batch-fail")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.run_notes.postings_analyzed == 0
    assert any("batch" in w.lower() for w in brief.run_notes.warnings)
    assert brief.market_stats["demand"]["relevant_postings"] > 0


def test_invented_numbers_are_replaced(settings):
    app = _app(settings, models=FakeModels(invent_numbers=True))
    cfg = _cfg("grounding")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert all(987654 not in numbers_in(i.statement) for i in brief.insights)
    assert any("not in the data" in w for w in brief.run_notes.warnings)


def test_unresolvable_market_stops_cleanly(settings):
    app = _app(settings)
    cfg = _cfg("nowhere")
    app.invoke({"request": {"raw_text": "Nowhere Analyst, Atlantis"}}, cfg)
    for _ in range(settings.max_clarify_rounds):
        assert app.get_state(cfg).interrupts
        app.invoke(Command(resume="not sure"), cfg)
    values = app.get_state(cfg).values
    assert not app.get_state(cfg).interrupts
    assert values["brief"] is None
    assert "not generated" in values["brief_markdown"]


def test_store_remembers_currency_across_runs(settings):
    store = InMemoryStore()
    settings = settings.__class__(**{**settings.__dict__, "fx_rates": {"INR_USD": 0.012}, "fx_as_of": "2026-12-01"})
    app = _app(settings, store=store)
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore", "currency": "USD"}}, _cfg("run1"))
    first = _brief(app, _cfg("run1"))
    assert first.currency == "USD"
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, _cfg("run2"))
    second = _brief(app, _cfg("run2"))
    assert second.currency == "USD"
    assert any("saved preference" in a for a in second.run_notes.assumptions)


def test_currency_without_fx_falls_back_to_market(settings):
    app = _app(settings)
    cfg = _cfg("fx")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore", "currency": "EUR"}}, cfg)
    brief = _brief(app, cfg)
    assert brief.currency == "INR"
    assert any("FX rate" in w for w in brief.run_notes.warnings)


def test_sqlite_store_persists(tmp_path, settings):
    from langgraph.store.sqlite import SqliteStore

    path = tmp_path / "prefs.sqlite"
    for run, currency in (("a", "INR"), ("b", None)):
        conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        app = _app(settings, store=store)
        req = {"raw_text": "Data Analyst, Bangalore"}
        if currency:
            req["currency"] = currency
        app.invoke({"request": req}, _cfg(run))
        if run == "b":
            assert any("saved preference" in a for a in _brief(app, _cfg(run)).run_notes.assumptions)
        conn.close()


def test_quota_errors_are_named_and_the_brief_still_completes(settings):
    from talent_scout.graph import QUOTA_HINT
    from talent_scout.schemas import BriefNarrative

    quota = "429 RESOURCE_EXHAUSTED: quota exceeded for generate_content_free_tier_requests"
    app = _app(settings, models=FakeModels(fail_schemas={BriefNarrative: quota}))
    cfg = _cfg("quota")
    app.invoke({"request": {"raw_text": "Data Analyst, Bangalore"}}, cfg)
    brief = _brief(app, cfg)
    assert any(QUOTA_HINT in w and "RESOURCE_EXHAUSTED" in w for w in brief.run_notes.warnings)
    assert brief.insights and brief.summary  # computed text replaces the failed narrative


def test_failure_reasons_never_echo_api_keys():
    from talent_scout.graph import _llm_failure

    reason = _llm_failure(RuntimeError("401 https://example.test/v1?key=SECRET123&alt=json"))
    assert "SECRET123" not in reason and "key=***" in reason
