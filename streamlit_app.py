"""Talent Market Scout on the web.

A public Streamlit page in front of the same LangGraph agent the CLI runs. Anyone can open it and run a
search. A daily cap on free runs protects the deployer's free Gemini quota, and an access password lifts
the cap for one browser session. Run locally with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from talent_scout import web  # noqa: E402
from talent_scout.config import ConfigError, Settings  # noqa: E402
from talent_scout.graph import QUOTA_HINT, build_graph  # noqa: E402
from talent_scout.guards import md_escape  # noqa: E402
from talent_scout.schemas import MarketBrief  # noqa: E402

web.configure_logging()
LOG = logging.getLogger("talent_scout.web")

st.set_page_config(page_title="Talent Market Scout", page_icon=":material/query_stats:", layout="centered")

CSS = """
:root {
  --paper: #ffffff; --mist: #f5f5f7; --ink: #1d1d1f; --graphite: #6e6e73; --hairline: #d2d2d7;
  --blue: #0071e3; --link: #0066cc; --green: #1d7d4a; --orange: #b64400; --red: #d70015;
  --sf-text: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, "Helvetica Neue", Helvetica, Arial, sans-serif;
  --sf-display: -apple-system, BlinkMacSystemFont, "SF Pro Display", Inter, "Helvetica Neue", Helvetica, Arial, sans-serif;
}
[data-testid="stHeader"] { display: none; }
.stApp { background: var(--paper); -webkit-font-smoothing: antialiased; }
[data-testid="stMainBlockContainer"] { max-width: 980px; padding: 0 22px 96px; }

/* Local nav: product name left, run status right, hairline running edge to edge (ink overflow, no scrolling). */
.tms-nav { display: flex; justify-content: space-between; align-items: center; gap: 16px; height: 52px;
  border-image: linear-gradient(to top, rgba(0, 0, 0, .16) 1px, transparent 1px) fill 0 // 0 100vmax; }
.tms-brand { font-family: var(--sf-display); font-size: 21px; font-weight: 600; letter-spacing: .011em; color: var(--ink); }
.tms-runs { font-family: var(--sf-text); font-size: 12px; letter-spacing: -.01em; color: var(--graphite); text-align: right; }

/* Hero */
.tms-hero { text-align: center; padding: 76px 0 40px; }
.tms-hero h1 { font-family: var(--sf-display); font-size: 56px; line-height: 1.0714; font-weight: 600;
  letter-spacing: -.015em; color: var(--ink); margin: 0 auto; padding: 0; max-width: 12.5em; }
.tms-hero p { font-family: var(--sf-display); font-size: 24px; line-height: 1.3; letter-spacing: .005em;
  color: var(--graphite); margin: 18px auto 0; max-width: 26em; }
.st-key-hero_form { max-width: 760px; margin: 0 auto; }
.st-key-request_text [data-testid="stTextInputRootElement"] { height: 56px; border-radius: 999px;
  background: var(--mist); border-color: transparent; transition: background-color .2s, box-shadow .2s; }
.st-key-request_text [data-testid="stTextInputRootElement"]:focus-within { background: var(--paper);
  border-color: var(--blue); box-shadow: 0 0 0 4px rgba(0, 113, 227, .16); }
.st-key-request_text input { font-family: var(--sf-text); font-size: 19px; letter-spacing: -.01em; height: 54px; padding: 0 26px; }
.st-key-request_text input::placeholder { color: #86868b; opacity: 1; }
.st-key-hero_form [data-testid="stBaseButton-primaryFormSubmit"] { min-height: 56px; padding: 0 30px;
  font-size: 17px; letter-spacing: -.01em; }
.st-key-try_pick [data-testid="stButtonGroup"] > div,
.st-key-example_pick [data-testid="stButtonGroup"] > div { flex-wrap: wrap; justify-content: center; align-items: center; row-gap: 8px; }
.st-key-try_pick [data-testid="stButtonGroup"] button,
.st-key-example_pick [data-testid="stButtonGroup"] button { flex: 0 0 auto; }
.st-key-try_pick [data-testid="stButtonGroup"] > div::before { content: "Try"; font-family: var(--sf-text); font-size: 14px;
  color: var(--graphite); margin-right: 6px; }
.st-key-hero_more [data-testid="stPopover"] button { color: var(--link); font-size: 15px; }
[data-testid="stBaseButton-tertiary"] { color: var(--link); }

/* Headings and copy used across states */
.tms-h3 { font-family: var(--sf-display); font-size: 32px; line-height: 1.125; font-weight: 600; letter-spacing: .004em;
  color: var(--ink); margin: 64px 0 8px; padding: 0; }
.tms-note { font-family: var(--sf-text); font-size: 15px; line-height: 1.47; color: var(--graphite); margin: 6px 0 0; }
.tms-h3.tms-tight { margin-top: 40px; }
.tms-center { text-align: center; }
.st-key-pause_form { max-width: 680px; }
.st-key-examples { margin-top: 24px; }

/* Brief */
.tms-result { padding: 56px 0 0; }
.tms-running { padding-bottom: 20px; }
.tms-result-title { font-family: var(--sf-display); font-size: 48px; line-height: 1.0834; font-weight: 600;
  letter-spacing: -.01em; color: var(--ink); margin: 0; padding: 0; }
.tms-lead { font-family: var(--sf-display); font-size: 21px; line-height: 1.381; letter-spacing: .011em;
  color: var(--ink); margin: 18px 0 0; max-width: 40em; }
.tms-outlook { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; margin: 22px 0 0;
  font-family: var(--sf-text); font-size: 17px; line-height: 1.47; color: var(--ink); max-width: 44em; }
.tms-pill { display: inline-block; padding: 3px 14px; border: 1px solid currentColor; border-radius: 999px;
  font-size: 14px; font-weight: 600; white-space: nowrap; }
.tms-pill.fav { color: var(--green); } .tms-pill.comp { color: var(--orange); } .tms-pill.hard { color: var(--red); }
.tms-pill.none { color: var(--graphite); }
.tms-figures { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 40px 0 0; }
.tms-tile { background: var(--mist); border-radius: 28px; padding: 30px 24px 26px; }
.tms-figure { font-family: var(--sf-display); font-size: 40px; line-height: 1.1; font-weight: 600; letter-spacing: -.01em;
  color: var(--ink); font-variant-numeric: tabular-nums; }
.tms-unit { font-size: .6em; margin-left: .18em; letter-spacing: 0; }
.tms-caption { font-family: var(--sf-text); font-size: 14px; line-height: 1.43; color: var(--graphite); margin-top: 10px; }
.stHtml ul.tms-insights { list-style: none; margin: 16px 0 0; padding: 0; }
.stHtml ul.tms-insights li { padding: 20px 0; border-top: 1px solid var(--hairline); margin: 0; }
.stHtml ul.tms-insights li:last-child { border-bottom: 1px solid var(--hairline); }
.tms-insight { font-family: var(--sf-text); font-size: 19px; line-height: 1.42; letter-spacing: .012em; color: var(--ink); margin: 0; max-width: 44em; }
.tms-meta { font-family: var(--sf-text); font-size: 14px; line-height: 1.43; color: var(--graphite); margin: 6px 0 0; }
.tms-recs { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 16px 0 0; }
.tms-rec { background: var(--mist); border-radius: 18px; padding: 24px 26px; }
.tms-rec-wide { grid-column: 1 / -1; }
.tms-rec-label { font-family: var(--sf-text); font-size: 14px; color: var(--graphite); margin: 0; }
.tms-rec-value { font-family: var(--sf-display); font-size: 28px; line-height: 1.14; font-weight: 600; color: var(--ink); margin: 6px 0 0; }
.tms-chips { margin-top: 12px; }
.tms-chip { display: inline-block; margin: 0 8px 8px 0; padding: 8px 16px; border-radius: 999px; background: var(--paper);
  font-family: var(--sf-text); font-size: 15px; color: var(--ink); }
.tms-chip-share { color: var(--graphite); margin-left: 4px; font-variant-numeric: tabular-nums; }
.tms-footer { margin: 80px 0 0; padding-top: 18px; border-top: 1px solid var(--hairline);
  font-family: var(--sf-text); font-size: 12px; line-height: 1.5; color: var(--graphite); }
[class*="st-key-brief_detail_"] details { border: 0; border-top: 1px solid var(--hairline); border-radius: 0; }
[class*="st-key-detail_method_"] details { border-bottom: 1px solid var(--hairline); }
[class*="st-key-brief_detail_"] summary { padding-left: 0; padding-right: 0; }
[class*="st-key-brief_detail_"] summary p { font-size: 19px; font-weight: 600; letter-spacing: .012em; }
[class*="st-key-brief_actions_"] { margin-top: 28px; }
@media (max-width: 734px) {
  [data-testid="stMainBlockContainer"] { padding: 0 16px 72px; }
  .tms-brand { font-size: 17px; }
  .tms-hero { padding: 48px 0 28px; }
  .tms-hero h1 { font-size: 40px; line-height: 1.1; }
  .tms-hero p { font-size: 19px; line-height: 1.42; }
  .tms-result { padding-top: 40px; }
  .tms-result-title { font-size: 32px; line-height: 1.125; }
  .tms-lead { font-size: 19px; }
  .tms-figures { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .tms-tile { border-radius: 22px; padding: 22px 18px 20px; }
  .tms-figure { font-size: 30px; }
  .tms-recs { grid-template-columns: 1fr; }
  .tms-h3 { font-size: 26px; margin-top: 48px; }
}
@media (prefers-reduced-motion: reduce) {
  .st-key-request_text [data-testid="stTextInputRootElement"] { transition: none; }
}
"""

STALE_SLOTS = 14  # more than the top-level elements on any other screen
RUNNING_NOTE = (
    "Reading live job postings now. A brief takes five to seven minutes on the free AI tier, and each step shows "
    "below as it finishes."
)

SESSION_DEFAULTS: dict[str, Any] = {
    "phase": "idle",  # idle | running | paused | done | error
    "thread_id": None,
    "request_payload": None,
    "pending": None,
    "result": None,
    "error": None,
    "notice": None,
    "unlocked": False,
    "pw_attempts": 0,
    "request_text": "",
}


def _host_secrets() -> dict[str, Any]:
    try:
        return dict(st.secrets.items())
    except Exception:  # no secrets file when running locally
        return {}


@st.cache_resource(show_spinner=False)
def services() -> dict[str, Any]:
    """One agent, checkpointer, throttle and run counter shared by every visitor."""
    web.apply_secrets(_host_secrets())
    settings = Settings.from_env()
    checkpointer = InMemorySaver()
    app = build_graph(
        models=web.make_models(settings),
        client=web.make_client(settings),
        settings=settings,
        checkpointer=checkpointer,
        store=None,  # no cross-visitor memory on a public page
    )
    return {
        "app": app,
        "checkpointer": checkpointer,
        "gate": web.RunGate(web.public_daily_runs()),
        "password": web.access_password(),
        "threads": {},  # thread_id -> start time, so abandoned runs can be cleared from memory
        "threads_lock": threading.Lock(),
    }


STALE_RUN_SECONDS = 2 * 60 * 60


def track_thread(svc: dict[str, Any], thread_id: str) -> None:
    """Remember a new run and forget runs that visitors abandoned hours ago (closed tab, lost connection)."""
    now = time.monotonic()
    with svc["threads_lock"]:
        for old_id, started in list(svc["threads"].items()):
            if now - started > STALE_RUN_SECONDS:
                svc["checkpointer"].delete_thread(old_id)
                del svc["threads"][old_id]
        svc["threads"][thread_id] = now


def forget_thread(svc: dict[str, Any], thread_id: str | None) -> None:
    if not thread_id:
        return
    with svc["threads_lock"]:
        svc["threads"].pop(thread_id, None)
    svc["checkpointer"].delete_thread(thread_id)


@st.cache_data(show_spinner=False)
def load_examples() -> dict[str, dict[str, Any]]:
    """Finished briefs committed under samples/, shown instantly without spending a run."""
    examples: dict[str, dict[str, Any]] = {}
    for path in sorted((ROOT / "samples").glob("*/brief.json")):
        try:
            brief = MarketBrief.model_validate(json.loads(path.read_text(encoding="utf-8"))).model_dump(mode="json")
        except Exception:
            continue
        markdown_path = path.with_name("brief.md")
        markdown = markdown_path.read_text(encoding="utf-8") if markdown_path.exists() else ""
        examples[f"{brief['role']}, {brief['location']}"] = {
            "brief": brief,
            "markdown": markdown,
            "warnings": brief["run_notes"]["warnings"],
        }
    return examples


def _config() -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": st.session_state.thread_id,
            "review_plan": bool(st.session_state.get("opt_review", False)),
            "user_id": "web",
        },
        "recursion_limit": 100,
    }


def _runs_text(svc: dict[str, Any]) -> str:
    if st.session_state.unlocked:
        return "Unlimited runs this session"
    gate: web.RunGate = svc["gate"]
    limit = gate.daily_limit
    return f"{gate.remaining()} of {limit} free run{'s' if limit != 1 else ''} left today"


def _finish(svc: dict[str, Any], values: dict[str, Any]) -> None:
    st.session_state.update(
        phase="done",
        pending=None,
        result={
            "brief": values.get("brief"),
            "markdown": values.get("brief_markdown") or "",
            "warnings": list(values.get("warnings") or []),
        },
    )
    forget_thread(svc, st.session_state.thread_id)


def advance(svc: dict[str, Any], payload: Any) -> None:
    """Run the agent until it pauses for the visitor or finishes, showing each step as it happens."""
    app, config = svc["app"], _config()
    steps: list[str] = []
    # The label stays fixed: changing it resets the box to collapsed. Updates arrive as each step finishes.
    with st.status("Building the brief", expanded=True) as status:
        try:
            for chunk in app.stream(payload, config, stream_mode="updates"):
                for node in chunk:
                    label = web.STEP_LABELS.get(node)
                    if label and label not in steps:
                        steps.append(label)
                        status.write(f":material/check: {label}")
        except Exception as exc:  # shown to the visitor in plain words; details stay in the server log
            LOG.exception("Run %s stopped", st.session_state.thread_id)
            if not steps and not st.session_state.unlocked and isinstance(payload, dict):
                svc["gate"].refund()  # it failed before doing any work, so the visitor keeps the run
            status.update(label="The run stopped", state="error", expanded=False)
            st.session_state.update(phase="error", error=web.friendly_error(exc))
            st.rerun()
        snapshot = app.get_state(config)
        if snapshot.interrupts:
            status.update(label="Waiting for your answer", state="complete", expanded=False)
            st.session_state.update(phase="paused", pending=snapshot.interrupts[0].value)
        else:
            status.update(label="Brief ready", state="complete", expanded=False)
            _finish(svc, snapshot.values)
    st.rerun()


def settle(svc: dict[str, Any]) -> None:
    """Drive the current run forward: start it, resume it with the visitor's answer, or pick it up from its
    last checkpoint after a click interrupted the page mid-run."""
    answer = st.session_state.pop("resume_value", None)
    if answer is not None:
        advance(svc, Command(resume=answer))
    snapshot = svc["app"].get_state(_config())
    if snapshot.interrupts:
        st.session_state.update(phase="paused", pending=snapshot.interrupts[0].value)
        st.rerun()
    if snapshot.next:
        advance(svc, None)
    if snapshot.values.get("brief_markdown"):
        _finish(svc, snapshot.values)
        st.rerun()
    advance(svc, st.session_state.request_payload)


def start_run(svc: dict[str, Any]) -> None:
    try:
        text = web.clean_request(st.session_state.request_text)
    except ValueError as exc:
        st.session_state.notice = str(exc)
        return
    currency = (st.session_state.get("opt_currency") or "").strip().upper()
    if currency and not re.fullmatch(r"[A-Z]{3}", currency):
        st.session_state.notice = "Pay currency must be a three-letter code such as USD or INR, or left empty."
        return
    if not st.session_state.unlocked and not svc["gate"].try_consume():
        message = f"Today's free runs are used up. They come back at {web.reset_time_text(tz_name=st.context.timezone)}."
        if svc["password"]:
            message += " An access password keeps you going now."
        if load_examples():
            message += " The finished briefs below open without using a run."
        st.session_state.notice = message
        return
    request: dict[str, Any] = {"raw_text": text}
    seniority = st.session_state.get("opt_seniority", "Any")
    work_mode = st.session_state.get("opt_work_mode", "Any")
    if seniority != "Any":
        request["seniority"] = seniority.lower()
    if work_mode != "Any":
        request["work_mode"] = {"On-site": "onsite"}.get(work_mode, work_mode.lower())
    if currency:
        request["currency"] = currency
    thread_id = str(uuid.uuid4())
    track_thread(svc, thread_id)
    st.session_state.update(
        thread_id=thread_id,
        phase="running",
        request_payload={"request": request},
        pending=None,
        result=None,
        error=None,
        notice=None,
    )


def resume(value: Any) -> None:
    st.session_state.update(phase="running", pending=None, resume_value=value)
    st.rerun()


def reset_to_start() -> None:
    st.session_state.pop("resume_value", None)
    st.session_state.update(phase="idle", thread_id=None, request_payload=None, pending=None, result=None, error=None)


def _fill_example() -> None:
    pick = st.session_state.get("try_pick")
    if pick:
        st.session_state.request_text = pick
    st.session_state.try_pick = None


def render_request_form(svc: dict[str, Any]) -> None:
    st.html(web.hero_html())
    with st.container(key="hero_form"):
        with st.form("request", border=False):
            field, button = st.columns([4, 1.3], vertical_alignment="bottom", gap="small")
            field.text_input(
                "Role and location",
                key="request_text",
                placeholder="Role and location",
                max_chars=web.MAX_REQUEST_CHARS,
                label_visibility="collapsed",
            )
            submitted = button.form_submit_button("Get the brief", type="primary", width="stretch")
        st.pills(
            "Examples",
            list(web.EXAMPLE_REQUESTS),
            key="try_pick",
            on_change=_fill_example,
            label_visibility="collapsed",
            width="stretch",
        )
        with st.container(horizontal=True, horizontal_alignment="center", gap="medium", key="hero_more"):
            with st.popover("More options", type="tertiary"):
                st.selectbox("Seniority", ["Any", "Entry", "Mid", "Senior", "Lead"], key="opt_seniority")
                st.selectbox("Work mode", ["Any", "Remote", "Hybrid", "On-site"], key="opt_work_mode")
                st.text_input("Pay currency", key="opt_currency", placeholder="Local currency", max_chars=3)
                st.toggle("Let me check the search plan before it searches", key="opt_review")
            if svc["password"] and not st.session_state.unlocked:
                with st.popover("Have an access password?", type="tertiary"):
                    render_unlock(svc)
        if st.session_state.notice:
            st.info(st.session_state.notice)
        if st.session_state.phase == "error" and st.session_state.error:
            st.error(st.session_state.error)
    if submitted:
        start_run(svc)
        st.rerun()


def render_unlock(svc: dict[str, Any]) -> None:
    if st.session_state.pw_attempts >= web.MAX_PASSWORD_ATTEMPTS:
        st.caption("Too many attempts. Reload the page to try again.")
        return
    with st.form("unlock", border=False):
        entered = st.text_input("Access password", type="password", key="pw_input")
        attempt = st.form_submit_button("Unlock unlimited runs", type="primary")
    if attempt:
        if web.password_matches(entered, svc["password"]):
            st.session_state.update(unlocked=True, notice="Unlimited runs are unlocked for this session.")
        else:
            st.session_state.pw_attempts += 1
            st.session_state.notice = "That password didn't match."
        st.rerun()


def render_clarification(pause: dict[str, Any]) -> None:
    questions: list[str] = pause["questions"]
    st.html(
        f'<h3 class="tms-h3 tms-tight">{web.questions_title(len(questions))}</h3>'
        '<p class="tms-note">Your answers point the search at the right postings.</p>'
    )
    with st.container(key="pause_form"), st.form(f"clarify_{pause['round']}", border=False):
        for i, question in enumerate(questions):
            st.text_input(md_escape(question), key=f"clarify_{pause['round']}_{i}", max_chars=web.MAX_ANSWER_CHARS)
        go = st.form_submit_button("Continue", type="primary")
    if go:
        resume({q: web.clean_answer(st.session_state.get(f"clarify_{pause['round']}_{i}", "")) for i, q in enumerate(questions)})


def render_plan_review(pause: dict[str, Any]) -> None:
    plan = pause["plan"]
    st.html(
        '<h3 class="tms-h3 tms-tight">Check the search plan</h3>'
        '<p class="tms-note">Change anything that looks off, then start the search.</p>'
    )
    with st.container(key="pause_form"), st.form("plan_review", border=False):
        titles = st.text_area("Job titles to search, one per line", value="\n".join(plan["title_variants"]))
        where = st.text_input("Where", value=plan["where"])
        days = st.number_input("Posted within the last (days)", min_value=1, max_value=120, value=int(plan["max_days_old"]))
        go = st.form_submit_button("Search with this plan", type="primary")
    if go:
        changes: dict[str, Any] = {}
        new_titles = [" ".join(t.split())[:80] for t in titles.splitlines() if t.strip()][:6]
        if new_titles and new_titles != plan["title_variants"]:
            changes["title_variants"] = new_titles
        new_where = " ".join(where.split())[:80]
        if new_where and new_where != plan["where"]:
            changes["where"] = new_where
        if int(days) != int(plan["max_days_old"]):
            changes["max_days_old"] = int(days)
        resume(changes or "approve")


def render_brief(result: dict[str, Any], key: str, *, start_over: bool = False) -> None:
    brief = result.get("brief")
    markdown = result.get("markdown") or ""
    if not brief:
        st.html('<h3 class="tms-h3">No brief this time</h3>')
        st.markdown(markdown)
        if start_over:
            st.button("Try another request", on_click=reset_to_start, type="primary")
        return
    st.html(web.brief_header_html(brief))
    if any(QUOTA_HINT in w for w in result.get("warnings", [])):
        st.warning("The AI service hit its free-tier limit during this run, so parts of this brief used simpler fallbacks.")
    st.html(web.figures_html(brief))
    st.html(web.insights_html(brief))
    st.html(web.recommendations_html(brief))
    st.html('<h3 class="tms-h3">The detail</h3>')
    with st.container(key=f"brief_detail_{key}"):
        with st.expander("Market data", key=f"detail_market_{key}"):
            render_market_data(brief)
        with st.expander("How this brief was made", key=f"detail_method_{key}"):
            notes = markdown.split("## Run notes", 1)
            st.markdown(notes[1] if len(notes) == 2 else "Run notes are in the data download.")
    slug = re.sub(r"[^a-z0-9]+", "-", f"{brief['role']} {brief['location']}".lower()).strip("-") or "brief"
    with st.container(horizontal=True, vertical_alignment="center", gap="medium", key=f"brief_actions_{key}"):
        if start_over:
            st.button("Get another brief", on_click=reset_to_start, type="primary")
        st.download_button(
            "Download the brief", markdown, file_name=f"{slug}-brief.md", mime="text/markdown",
            key=f"md_{key}", on_click="ignore", type="tertiary", icon=":material/download:",
        )
        st.download_button(
            "Download the data", json.dumps(brief, indent=2, ensure_ascii=False), file_name=f"{slug}-brief.json",
            mime="application/json", key=f"json_{key}", on_click="ignore", type="tertiary", icon=":material/download:",
        )


def render_market_data(brief: dict[str, Any]) -> None:
    demand = brief["market_stats"]["demand"]
    comp = brief["market_stats"]["compensation"]
    skills = brief["market_stats"]["skills"]["top"]
    currency = comp.get("currency") or brief["currency"]
    if comp.get("median") is not None:
        st.write(
            f"Yearly pay from {comp['postings_with_usable_pay']} postings: 25th percentile "
            f"{web.compact_money(comp['p25'], currency)}, median {web.compact_money(comp['median'], currency)}, "
            f"75th percentile {web.compact_money(comp['p75'], currency)}. Estimated salaries excluded: "
            f"{comp.get('estimated_only_excluded', 0)}."
        )
    if demand.get("top_employers"):
        st.dataframe(
            [{"Employer": e["employer"], "Postings": e["postings"]} for e in demand["top_employers"]],
            hide_index=True, width="stretch",
        )
    if skills:
        st.dataframe(
            [{"Skill": s["skill"], "Postings": s["postings"], "Share": f"{round(s['share'] * 100)}%"} for s in skills],
            hide_index=True, width="stretch",
        )


def render_examples() -> None:
    examples = load_examples()
    if not examples:
        return
    with st.container(key="examples"):
        st.html(
            '<h3 class="tms-h3 tms-center">Or open a finished brief</h3>'
            '<p class="tms-note tms-center">These open instantly and don\'t use a run.</p>'
        )
        pick = st.pills("Finished briefs", list(examples), key="example_pick", label_visibility="collapsed", width="stretch")
        if pick:
            render_brief(examples[pick], key="example_" + re.sub(r"[^a-z0-9]+", "_", pick.lower()).strip("_"))


def main() -> None:
    st.html(f"<style>{CSS}</style>")
    for key, value in SESSION_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    try:
        svc = services()
    except ConfigError as exc:
        st.html(web.nav_html("Setup needed"))
        st.error(
            "This app isn't configured yet. In the app's Secrets, add GOOGLE_API_KEY, ADZUNA_APP_ID and "
            f"ADZUNA_APP_KEY, then reboot the app. Details: {exc}"
        )
        st.stop()

    st.html(web.nav_html(_runs_text(svc)))
    phase = st.session_state.phase
    asked = ((st.session_state.request_payload or {}).get("request") or {}).get("raw_text", "")
    if phase == "running":
        st.html(web.running_html(asked, RUNNING_NOTE))
        # Streamlit keeps the previous screen's elements on the page, faded, until a run ends, and a run here
        # lasts minutes. Plain placeholders take over every position the earlier screens used, and the
        # progress box goes at a position none of them used, so nothing from the last screen lingers.
        for _ in range(STALE_SLOTS):
            st.empty()
        progress = st.container()
        st.html(web.footer_html())
        with progress:
            settle(svc)
        return
    elif phase == "paused":
        pause = st.session_state.pending or {}
        if pause.get("type") == "clarification":
            st.html(web.running_html(asked, "Answer below and the search picks up where it left off."))
            render_clarification(pause)
        elif pause.get("type") == "plan_review":
            st.html(web.running_html(asked, "Here is what the agent is about to search for."))
            render_plan_review(pause)
        else:
            reset_to_start()
            st.rerun()
        st.button("Start over", on_click=reset_to_start, type="tertiary")
    elif phase == "done":
        render_brief(st.session_state.result or {}, key="result", start_over=True)
    else:
        render_request_form(svc)
        render_examples()
    st.html(web.footer_html())


main()
