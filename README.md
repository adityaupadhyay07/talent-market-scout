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
pip install -e ".[anthropic,dev]"   # or .[openai] / .[google] / .[all]
cp .env.example .env                 # add your LLM key and Adzuna app_id / app_key
scout run "Data Analyst, Bangalore"
```

Python 3.11 or newer is required. You can get a free Adzuna key at <https://developer.adzuna.com>.

### Commands

| Command | What it does |
|---|---|
| `scout run "Engineer, Texas"` | Interactive run. Answer the questions in the terminal. |
| `scout run "Data Analyst, Bangalore" --auto-approve-plan` | Skips the plan-review pause. |
| `scout run "..." --currency USD` | Reports pay in USD. This needs `SCOUT_FX_RATES` when USD is not the market's currency. |
| `scout run "..." --answers-file answers.json --out out/` | Non-interactive run. Writes `brief.md`, `brief.json` and `transcript.json`. |
| `scout graph` | Prints the graph as Mermaid. |
| `scripts/run_samples.sh` | Regenerates the two sample runs in `samples/`. |
| `pytest` | Runs 53 offline tests, using a fake LLM and a fake jobs API. |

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
| `SCOUT_MODEL` | — | `provider:model`, e.g. `anthropic:claude-sonnet-5-5`. OpenAI (`openai:`) and Gemini (`google_genai:`) models work the same way once their extra is installed. The run stops at startup if that provider's API key is missing |
| `SCOUT_FALLBACK_MODEL` | empty | Used after the primary model fails 3 structured-output attempts |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | — | Jobs API credentials |
| `SCOUT_MIN_POSTINGS` | 25 | Relevant postings needed before the agent stops broadening |
| `SCOUT_MAX_POSTINGS` | 300 | Cap on postings analyzed per run (newest first) |
| `SCOUT_BATCH_SIZE` | 40 | Postings per LLM analysis batch |
| `SCOUT_MAX_RETRIES` | 2 | Broaden-and-refetch attempts |
| `SCOUT_MAX_CLARIFY_ROUNDS` | 2 | Clarifying rounds before the agent proceeds on stated assumptions |
| `SCOUT_MAX_TOOL_CALLS` | 4 | Tool calls the model may make per fetch attempt |
| `SCOUT_STORE_PATH` | `.scout/store.sqlite` | Long-term preference store |
| `SCOUT_FX_RATES` | empty | Static FX table, e.g. `{"INR_USD": 0.012, "as_of": "2026-12-01"}` |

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
| Vague request or vague answer | Loops back through the clarity check. After the maximum rounds it proceeds on stated assumptions, or ends with an explanatory note if no market can be searched |
| Missing or inconsistent pay | Estimated salaries excluded; periods inferred and recorded; no salary band (with a note) when fewer than 3 values exist |
| Jobs API 429, 5xx or timeouts | Retried with exponential backoff (and `Retry-After` honored); per-call throttle of 1.1 s |
| Jobs API 400, 401 or 403 | Not retried. The model is told not to retry; a run where every call fails skips broadening and still produces a brief that explains the failure |
| Malformed LLM output | 3 retries, then the fallback model, then a deterministic fallback for that node. Hallucinated posting IDs are dropped; missing IDs are re-requested once |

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

## Project layout

```
src/talent_scout/
  graph.py      state, nodes, routing, compilation
  tools.py      search_jobs @tool (returns Command to write postings into state)
  adzuna.py     HTTP client: retries, backoff, throttle, parsing
  schemas.py    Pydantic models for LLM outputs, records and the brief
  stats.py      deterministic statistics, confidence, outlook, grounding check
  normalize.py  dedupe, title matching, skill canonicalization, pay normalization
  prompts.py    all prompt text
  llm.py        provider-agnostic models with retry and fallback
  render.py     Markdown rendering
  cli.py        terminal interface, pause handling, sample output
tests/          53 offline tests (fake LLM + fake jobs API)
samples/        two sample runs (see samples/README.md)
WRITEUP.md      one-page design write-up
```
