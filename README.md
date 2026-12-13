# Talent Market Scout

A human-in-the-loop agent, built as an explicit **LangGraph** graph, that turns a hiring request such as
`"Data Analyst, Bangalore"` into an evidence-backed talent market brief. The brief covers how many jobs are
open, what they pay, which skills employers ask for, and how hard the role will be to hire. Every number in
the brief traces back to real postings from the Adzuna jobs API.

The agent:

1. Takes in the request and checks whether it is clear enough to search.
2. **Pauses** to ask 1–3 clarifying questions when it isn't (for example, "Engineer, Texas").
3. Drafts a search plan, and optionally **pauses** so the user can approve or edit it.
4. Fetches postings through a model-driven tool call, then removes duplicates and off-target titles.
5. Broadens the search, **at most twice**, when it finds too few relevant postings.
6. Analyzes the postings in parallel batches with LangGraph's `Send` API.
7. Computes all statistics in Python, then has the LLM write only the narrative around those numbers.
8. Writes the brief as JSON and Markdown, and remembers the user's preferred currency and work mode for
   later runs.

---

## Quick start

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv && source .venv/bin/activate
pip install -e ".[google,dev]"      # Gemini (default); or .[anthropic] / .[openai] / .[all]
cp .env.example .env                 # add GOOGLE_API_KEY and the Adzuna app_id / app_key
scout run "Data Analyst, Bangalore"
```

Python 3.11 or newer is required. Both keys are free: Gemini from Google AI Studio
(<https://aistudio.google.com>) and Adzuna from <https://developer.adzuna.com>. The default setup runs on
Gemini's free tier to keep LLM cost at zero, which limits how much one run can analyze; see
[Free-tier limits and bulk runs](#free-tier-limits-and-bulk-runs).

### Commands

| Command | What it does |
|---|---|
| `scout run "Engineer, Texas"` | Interactive run. Answer the questions in the terminal. |
| `scout run "Data Analyst, Bangalore" --auto-approve-plan` | Skips the plan-review pause. |
| `scout run "..." --currency USD` | Reports pay in USD. This needs `SCOUT_FX_RATES` when USD is not the market's currency. |
| `scout run "..." --answers-file answers.json --out out/` | Non-interactive run. Writes `brief.md`, `brief.json` and `transcript.json`. |
| `scout graph` | Prints the graph as Mermaid. |
| `scripts/run_samples.sh` | Regenerates the two sample runs in `samples/`. |
| `pytest` | Runs 150 offline tests, using a fake LLM and a fake jobs API. The web tests drive the real page headlessly. |

An answers file is a JSON object keyed by pause type. Each list item is the reply to one pause of that type,
in order, so a reply can never land on the wrong pause:

```json
{
  "clarification": ["Software engineer, in the Austin metro area only"],
  "plan_review": ["approve"]
}
```

A clarification reply can be one string covering every question (recommended, because the model chooses the
wording and order of its questions), a list of answers in question order, or a `{question: answer}` object.
A plan-review reply is `"approve"` or an object of fields to change. If the file runs out, a plan review is
approved and an extra clarifying round gets an empty reply, so the agent proceeds on its stated assumptions;
`transcript.json` marks each reply's `source` (`answers_file`, `default` or `interactive`). Without
`--answers-file`, a run whose stdin is not a terminal works until the agent pauses, then stops with an error
instead of hanging.

### Configuration (`.env`)

`scout` reads `.env` from the folder you run it in. Variables already set in the environment take precedence.

| Variable | Default | Purpose |
|---|---|---|
| `SCOUT_MODEL` | — | `provider:model`. `.env.example` uses `google_genai:gemini-3.6-flash`; Claude (`anthropic:claude-sonnet-5-5`) and OpenAI (`openai:`) models work the same way once their extra is installed. The run stops at startup if that provider's API key is missing |
| `SCOUT_FALLBACK_MODEL` | empty | Used after the primary model fails 3 structured-output attempts. `.env.example` uses `google_genai:gemini-3.5-flash-lite`, which has its own free-tier limits |
| `SCOUT_LLM_RPM` | empty (no throttle) | Requests per minute per model; every call, retry and parallel batch waits for a slot. `.env.example` sets 5 for Gemini's free tier |
| `SCOUT_THINKING_LEVEL` | empty (model default) | Gemini reasoning depth: `minimal`, `low`, `medium` or `high`. `low` makes each call faster and cheaper; check one run's quality before keeping it |
| `SCOUT_MAX_OUTPUT_TOKENS` | 8192 | Output-token cap per LLM call. `.env.example` sets 32768, because Gemini's reasoning tokens can count toward it |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | — | Jobs API credentials |
| `SCOUT_MIN_POSTINGS` | 25 | Relevant postings needed before the agent stops broadening |
| `SCOUT_MAX_POSTINGS` | 300 | Cap on postings analyzed per run (newest first). `.env.example` sets 120 for the free tier |
| `SCOUT_BATCH_SIZE` | 40 | Postings per LLM analysis batch |
| `SCOUT_MAX_RETRIES` | 2 | Broaden-and-refetch attempts |
| `SCOUT_MAX_CLARIFY_ROUNDS` | 2 | Clarifying rounds before the agent proceeds on stated assumptions |
| `SCOUT_MAX_TOOL_CALLS` | 4 | Tool calls the model may make per fetch attempt |
| `SCOUT_STORE_PATH` | `.scout/store.sqlite` | Long-term preference store |
| `SCOUT_FX_RATES` | empty | Static FX table, e.g. `{"INR_USD": 0.012, "as_of": "2026-12-01"}` |
| `SCOUT_PUBLIC_DAILY_RUNS` | 5 | Web app only: free runs per day across all visitors; 0 means password only |
| `SCOUT_APP_PASSWORD` | empty | Web app only: lifts the daily cap for one browser session; unset turns the unlock off |

## Web app

`streamlit_app.py` puts a public page in front of the same graph, for people who won't install a CLI. Anyone
with the link can run a search. A daily cap on free runs, shared by every visitor, protects the deployer's
free Gemini quota, and an access password lifts the cap for one browser session.

```bash
pip install -e ".[google,web]"
streamlit run streamlit_app.py       # reads the same .env
```

How it treats visitors:

- **Built for impatient visitors.** Example requests fill the input in one click, and the finished briefs
  in `samples/` open instantly without using a run. Progress lists each step as it finishes. Plan review is
  off unless the visitor turns it on under **More options**. Clarifying questions still pause a vague
  request, because a wrong search wastes the run.
- **Daily cap.** `SCOUT_PUBLIC_DAILY_RUNS` (default 5) free runs a day, reset at midnight Pacific along
  with Gemini's quota. The page shows the reset time in each visitor's own time zone. A run that fails
  before doing any work is given back. Unlocked sessions skip the cap.
- **Access password.** `SCOUT_APP_PASSWORD` is compared in constant time. Five wrong tries lock the form for
  that session. Leave it unset to turn the unlock off.
- **Input limits.** Requests are capped at 160 characters and screened with the same injection check used
  on postings. Everything shown on the page is HTML-escaped.
- **Housekeeping.** Runs abandoned mid-way are cleared from memory after two hours. Logs go to the host's
  log viewer with credentials masked, tracebacks included.

### Deploy on Streamlit Community Cloud (free)

1. Push this repository to GitHub as a public repo. `.streamlit/secrets.toml` is git-ignored, so keys stay
   out of it.
2. At <https://share.streamlit.io>, sign in with GitHub, click **Create app**, then **Yup, I have an app**.
3. Pick the repository, branch `main` and file `streamlit_app.py`. Optionally choose a subdomain under
   **App URL**.
4. Open **Advanced settings**, keep Python 3.12, and paste this into **Secrets** with your own values
   (`.streamlit/secrets.toml.example` has the same block):

   ```toml
   GOOGLE_API_KEY = "your-gemini-key"
   ADZUNA_APP_ID = "your-adzuna-app-id"
   ADZUNA_APP_KEY = "your-adzuna-app-key"
   SCOUT_PUBLIC_DAILY_RUNS = "5"
   SCOUT_APP_PASSWORD = "a-long-random-value"
   ```

5. Click **Save**, then **Deploy**. `requirements.txt` installs this project with the Gemini and web extras.
   The first build takes a few minutes.

On the free plan, an app with no visitors for 12 hours goes to sleep, and the next visitor wakes it. A
restart or sleep resets the run counter and drops any run in progress. The counter lives in the app's
process, which is fine on Community Cloud because each app runs as a single process.

---

## Architecture

```mermaid
graph TD;
  START([start]) --> intake
  intake --> assess_clarity
  assess_clarity -.clear.-> plan_search
  assess_clarity -.ambiguous.-> clarify["clarify ⏸ interrupt()"]
  assess_clarity -.unusable after max rounds.-> cannot_search
  clarify --> assess_clarity
  cannot_search --> END([end])
  plan_search --> review_plan["review_plan ⏸ interrupt()"]
  review_plan --> start_fetch
  start_fetch --> fetch_agent
  fetch_agent -.tool calls.-> tools["tools (search_jobs)"]
  fetch_agent -.done.-> collect
  tools -.budget left.-> fetch_agent
  tools -.budget used.-> collect
  collect -.too few and retries left.-> broaden
  collect -."enough (Send × N)".-> analyze_batch
  collect -.nothing to analyze.-> aggregate
  broaden --> start_fetch
  analyze_batch --> aggregate
  aggregate --> write_brief --> remember --> END
```

### The routing decisions

| Edge | Decision | Rule |
|---|---|---|
| `assess_clarity →` | Request clear? | The LLM's verdict, combined with hard checks: role known, location known, and country served by the jobs API. Ambiguous → `clarify`. After `SCOUT_MAX_CLARIFY_ROUNDS` rounds, the agent proceeds on the LLM's stated fallback assumptions, or stops cleanly if no searchable role and market exist. |
| `fetch_agent →` | More tool calls? | Goes to `tools` only if the model asked for a tool call. The per-attempt budget is enforced by trimming extra calls. |
| `tools →` | Budget left? | Goes back to the model if budget remains; otherwise to `collect`. |
| `collect →` | Enough postings? | Fewer than `SCOUT_MIN_POSTINGS` relevant postings, with retries left and no fatal API error → `broaden`. Otherwise fans out to one `analyze_batch` per batch via `Send`, or goes straight to `aggregate` if there is nothing to analyze. |

### State (`ScoutState`)

| Field | Type / reducer | Meaning |
|---|---|---|
| `request` | `HiringRequest` dict | Role, discipline, location, country, seniority, work mode, currency |
| `clarify_round` | int | Clarifying rounds completed |
| `pending_questions` | list | Questions for the next pause; empty means proceed |
| `clarify_blocked` | bool | Still no searchable role or market after the maximum number of rounds |
| `qa_log` | list, append | Every question and answer, for the run notes |
| `applied_prefs` | list | Fields filled from the long-term Store (not saved back) |
| `plan` | `SearchPlan` dict | Title variants, location, broader location, country, date window, target, excluded words |
| `plan_review` | str | How the plan was approved or edited |
| `fetch_attempt` | int | 0 for the first fetch; each broaden adds 1 (maximum 2) |
| `tool_calls_this_attempt` | int | Tool-call budget used in the current attempt |
| `messages` | `add_messages` | The fetch agent's conversation, reset at the start of each attempt |
| `postings` | dict, merge | Posting ID → posting, written by the tool and merged across calls |
| `fetch_log` | list, append | One `FetchRecord` per API call (query, counts, errors) |
| `kept_ids` | list | Deduplicated, title-matched, capped posting IDs |
| `funnel` | dict | Counts at each filtering step |
| `fetch_blocked` | bool | Every call failed with a non-retryable error (e.g. bad credentials) |
| `batch_results` | list, append | One `BatchResult` per parallel batch, written concurrently |
| `aggregation` | dict | Deterministic stats, facts, outlook and salary band |
| `brief`, `brief_markdown` | dict, str | The final output |
| `assumptions`, `warnings` | list, append | Everything that goes into the run notes |

State values are plain JSON dicts, not Pydantic objects, so checkpoints serialize without registering
custom types. Nodes rehydrate them with `Model.model_validate`.

### Key design decisions

- **The LLM never does arithmetic.** It returns only per-posting fields: relevance, normalized title,
  skills, and pay if stated in the text. Counts, medians, quartiles, shares, confidence tags and the
  outlook are all computed in `stats.py`. The brief-writing model receives a list of numbered **facts**
  and must cite fact IDs. `statement_is_grounded` checks every number in every model-written sentence
  against the cited facts, and replaces any sentence whose numbers can't be traced with the fact's
  computed text. The run notes record when this happens.
- **The tool writes to state; the model sees a summary.** `search_jobs` returns a LangGraph `Command`
  that merges full postings into `state.postings` and sends the model a one-line summary. This keeps
  hundreds of posting descriptions out of the conversation and the token bill.
- **The model decides the queries, with a safety net.** The model picks titles, pages and windows from
  the plan. If it makes no tool call at all, `collect` runs the planned queries directly and records a
  warning, so the run still finishes.
- **Broadening is a fixed, explainable ladder.** Retry 1 doubles the date window (to at least 60 days)
  and drops seniority words from titles. Retry 2 widens the location to the planner's `broader_where`
  (or the whole country) and a 120-day window. Each step is written into the brief's assumptions,
  including that the figures now cover a wider area.
- **Two pauses**, both using `interrupt()` and resumed with `Command(resume=...)` on the same thread:
  1. clarification, which loops back through `assess_clarity` so a vague answer is caught and the agent
     either asks again or proceeds on stated assumptions;
  2. plan review. An edit is validated against the `SearchPlan` schema; an invalid edit keeps the
     original plan and logs a warning.
- **Structured output everywhere.** `with_structured_output(PydanticModel)` is followed by a type check,
  retried 3 times with jitter, and then falls back to `SCOUT_FALLBACK_MODEL`. Every LLM node also has a
  non-LLM fallback (rule-based questions, a minimal plan, computed text), so a model outage degrades the
  brief instead of crashing it.
- **Long-term memory.** A `SqliteStore` keyed by `--user-id` saves the currency and work mode the user
  states explicitly. Later runs apply them as defaults and say so in the run notes.
- **Gemini by default, for cost.** The assessment makes the candidate pay for API usage, so the default
  configuration runs on Gemini's free tier, which needs no billing account. The LLM sits behind
  `init_chat_model`, so moving to Claude or OpenAI is a change to `.env`, not to code. The price of free is
  throughput; the next section covers what that means.

### Confidence tags

| Tag | Rule |
|---|---|
| **High** | 30 or more supporting postings and consistent values. For pay, the middle-50% spread is at most 60% of the median. For skills, 10 or more mentions. |
| **Medium** | 10–29 postings, or High-level counts with wide spread. For skills, 5 or more mentions. |
| **Low** | Fewer than 10 postings; directional only. |

Pay confidence drops one level when the spread is wide, and again when more than 30% of the values needed
their pay period inferred. An insight that cites several facts takes the lowest confidence and the smallest
posting count among them.

### Hiring outlook (a demand-side estimate)

Job postings show demand, not talent supply. So the outlook is built from demand signals: the number of
listings the API reports, the share posted in the last 14 days, and how many distinct employers are hiring.

| Rating | Rule |
|---|---|
| Hard to fill | 500+ listings **and** 50%+ posted in the last 14 days **and** 25+ distinct employers |
| Competitive | 100+ listings **or** 15+ distinct employers |
| Favourable | Otherwise (marked directional when under 10 postings) |
| Not enough data | No relevant postings were found |

### Data handling

- **Deduplication.** Same Adzuna ID, or the same title, normalized company, location and opening of the
  description. Separate openings with identical titles at one employer are kept, because their
  descriptions differ.
- **Relevance.** A cheap title filter (every core token of a planned title must appear), then the LLM's
  per-posting `relevant` verdict (which drops, for example, civil-engineer postings from a
  software-engineer search).
- **Pay.** Adzuna's `salary_is_predicted` salaries are estimates and are **never** counted as disclosed
  pay. Pay stated in the posting text, with its period, takes priority over Adzuna's salary fields. Values
  without a stated period are classed as hourly, monthly or annual using currency-specific thresholds, then
  annualized (2,080 hours, 12 months), and the brief records how many needed this. Other currencies are
  converted only with a configured FX rate; otherwise they're excluded, with a warning.
- **Skills.** Canonicalized through an alias table (`Postgres` / `postgresql` / `psql` → `PostgreSQL`),
  counted at most once per posting, with generic traits removed.

### Edge cases

| Case | Behavior |
|---|---|
| More than 200 postings | Split into batches of `SCOUT_BATCH_SIZE` and analyzed in parallel with `Send`; capped at `SCOUT_MAX_POSTINGS` (newest first), with a warning |
| Niche role or small location | Broadens twice, then continues with what it has. Low confidence tags and a "directional" warning appear in the brief |
| No relevant postings at all | The brief says so plainly, rates the outlook "Not enough data", and skips the narrative model call |
| Planner excludes a neighboring role that shares a word with the target (e.g. "Data Engineer" when searching "Data Analyst") | Exclusions filter posting titles only, as whole phrases, and any exclusion that would match the target title is dropped. The jobs API never receives them: its `what_exclude` drops any ad containing any one of the words, which once emptied a whole Data Analyst search |
| Vague request or vague answer | Loops back through the clarity check. After the maximum rounds it proceeds on stated assumptions, or ends with an explanatory note if no market can be searched |
| Missing or inconsistent pay | Estimated salaries excluded; periods inferred and recorded; no salary band (with a note) when fewer than 3 values exist |
| Jobs API 429, 5xx or timeouts | Retried with exponential backoff (and `Retry-After` honored); per-call throttle of 1.1 s |
| Jobs API 400, 401 or 403 | Not retried. The model is told not to retry; a run where every call fails skips broadening and still produces a brief that explains the failure |
| Malformed LLM output | 3 retries, then the fallback model, then a deterministic fallback for that node. Hallucinated posting IDs are dropped; missing IDs are re-requested once |
| LLM rate limit or daily quota (HTTP 429 `RESOURCE_EXHAUSTED`) | The `SCOUT_LLM_RPM` throttle spaces every call to stay under the per-minute cap. If the quota still runs out, each LLM step falls back as above, the run notes name the error, and the CLI prints a warning |
| Hostile posting text (prompt injection) | A posting that addresses an AI model is quarantined before the model sees it. Others are sent as labeled untrusted data, and every extracted value is checked against that posting's own text. See [Security](#security) |

---

## Free-tier limits and bulk runs

**Why Gemini.** The assessment makes the candidate pay for any API usage, so the agent defaults to Gemini's
free tier and costs nothing to run. Every number in the brief is still computed in Python from the postings,
so the choice of model affects extraction quality and wording, not the arithmetic.

**What the free tier allows.** Only a few requests per minute per model (roughly 5–15, depending on the
model) and a daily request cap for each Google Cloud project. The daily cap resets at midnight Pacific time,
which is 1:30 PM IST (12:30 PM IST while US daylight saving time is in effect). Exact numbers vary by model
and are shown in Google AI Studio. One run makes about 8–14 LLM calls, depending on clarifying rounds,
broadening and the number of analysis batches. To stay inside those limits, `.env.example`:

- throttles each model to 5 requests per minute (`SCOUT_LLM_RPM=5`), so a run takes about 5–7 minutes
  (measured on the deployed app; `SCOUT_THINKING_LEVEL=low` shortens it);
- analyzes at most the newest 120 postings (`SCOUT_MAX_POSTINGS=120`, three batches of 40) and says so in
  the brief when more were found;
- falls back to a different model (`gemini-3.5-flash-lite`), which has its own limits.

**Where bulk handling can still break.**

- **Daily quota.** Running many searches back to back can use up the daily quota. Calls then fail with HTTP
  429 `RESOURCE_EXHAUSTED`, and each LLM step falls back to its rule-based version: generic clarifying
  questions, a minimal search plan, title-only relevance, no extracted skills, and computed text instead
  of the narrative. Demand and pay figures are still computed from the postings. The run notes name the
  error and the CLI prints a warning. Wait for the daily reset, or use a paid key.
- **Large markets are sampled.** With the cap at 120, a role with thousands of open postings is analyzed
  from its newest 120, so skill shares and pay quartiles describe that sample, not the whole market. The
  "total listings" figure still comes from the jobs API.
- **One process at a time.** The throttle works within a single `scout` process. Two runs at once double
  the request rate and can trip the per-minute limit.
- **Data use.** Google may use free-tier traffic to improve its products. The prompts here contain only
  public job postings and the hiring request.

On a paid key, set `SCOUT_LLM_RPM=0`, raise `SCOUT_MAX_POSTINGS` to 300 or more, and the same code
analyzes larger markets in parallel batches without waiting.

---

## Security

Job postings are written by strangers, so the agent treats them as hostile input. An attacker controls the
title, company name and description of any posting Adzuna returns. They could try to give the model
instructions (prompt injection), push values into other postings' results, plant links or HTML in the
brief, or make the agent loop and run up costs.

**Contained by design**

- The model that reads postings has one tool, `search_jobs`, which can only query Adzuna. It has no file,
  shell, email or web access and never sees an API key, so a successful injection can distort a brief but
  cannot steal data or take actions.
- Every number is computed in Python, and model-written sentences whose numbers aren't in the facts are
  replaced.
- Model output must match the Pydantic schemas, and posting IDs the model invents are dropped.
- Tool calls, retries, broadening rounds and postings per run are all capped.

**Active defenses** (`guards.py`, each covered by tests that use hostile postings)

1. **Quarantine.** A posting whose text addresses an AI model ("ignore all previous instructions", "note
   to the AI", chat-role markup, this agent's schema field names, attempts to relabel other postings) is
   removed before any model sees it and excluded from every figure. The brief lists it. The patterns are
   narrow, so ordinary ads pass, including AI-engineering roles that mention system prompts.
2. **Untrusted-data framing.** The remaining postings reach the model as a JSON array labeled as
   untrusted data, under a system rule to extract from it and never follow instructions inside it. Job
   titles quoted back to the fetch model are screened and capped at 80 characters.
3. **Per-posting evidence checks.** Forty postings share one prompt, so text in one ad could otherwise
   set values for the others. After extraction, a stated pay figure survives only if its numbers appear in
   that posting's own text (with units such as LPA and K expanded) and are plausible for the period. A
   skill survives only if the posting names it or a known alias. The run notes count what was discarded,
   and any batch that rejects 60% or more of its title-matched postings is flagged.
4. **Safe output.** Links, HTML and URLs are stripped from model prose before it enters the brief. In
   `brief.md`, every value that came from a posting, the user or the model is escaped, and URLs are
   defanged (`hxxps://evil[.]example`), so nobody can plant a clickable link or HTML.
5. **Secrets.** Keys live only in `.env` (git-ignored) and never enter a prompt. Error text and logs mask
   `app_key=` and `key=` values. The HTTP library's request log, which would include Adzuna's key because
   Adzuna takes it in the URL, stays off even with `-v`.

**What remains**

- Screening matches patterns, so a reworded attack can get past it. The framing and evidence checks
  still apply, but a hostile ad can still distort the fields extracted from its own text, such as
  claiming a skill or a high pay figure that its text states. One posting barely moves medians or rankings
  across 120.
- Subtle manipulation of relevance within a batch is flagged, not reversed.
- Adzuna's structured salary fields are taken as published. Medians and quartiles damp outliers but don't
  remove them.

---

## Known limitations

- **Adzuna descriptions are truncated** (a few hundred characters), so skills are under-counted and
  pay stated late in a posting is missed. Skill shares are best read as relative rankings.
- **The outlook measures demand, not supply.** Without candidate-side data, "Hard to fill" means heavy,
  fresh demand rather than a measured talent shortage.
- **The period-inference thresholds are heuristics.** A very low annual salary can be read as monthly.
  The brief reports how many values were inferred, and confidence drops when inference is common.
- **The "total listings" count** is the largest count reported for any single query, not a deduplicated
  market size.
- **Broadening to a wider area** mixes in postings outside the requested location. The brief says so,
  but the figures are not split by area.
- **Static FX rates.** Pay conversion uses whatever rate is configured, not a live rate.
- **The checkpointer is in memory** (`InMemorySaver`), so a paused run resumes only within the same
  process. Swap in `SqliteSaver` for pause-and-come-back-later runs.
- **Free-tier throughput.** On the default Gemini free tier, runs are slow (about 5–7 minutes), large
  markets are sampled at 120 postings, and repeated runs can hit the daily quota. See
  [Free-tier limits and bulk runs](#free-tier-limits-and-bulk-runs).

## Project layout

```
src/talent_scout/
  graph.py      state, nodes, routing, compilation
  tools.py      search_jobs @tool (returns Command to write postings into state)
  adzuna.py     HTTP client: retries, backoff, throttle, parsing
  schemas.py    Pydantic models for LLM outputs, records and the brief
  stats.py      deterministic statistics, confidence, outlook, grounding check
  guards.py     injection screening, per-posting evidence checks, safe Markdown, secret redaction
  normalize.py  dedupe, title matching, skill canonicalization, pay normalization
  prompts.py    all prompt text
  llm.py        provider-agnostic models: retry, fallback, per-model throttle
  render.py     Markdown rendering
  cli.py        terminal interface, pause handling, sample output
  web.py        web app logic without Streamlit: daily cap, password, input checks, escaped HTML
streamlit_app.py  the public web page (Streamlit)
.streamlit/     theme and a secrets template for deployment
requirements.txt  what Streamlit Community Cloud installs
tests/          150 offline tests (fake LLM + fake jobs API)
samples/        two sample runs (see samples/README.md); the web app opens them instantly
WRITEUP.md      one-page design write-up
```
