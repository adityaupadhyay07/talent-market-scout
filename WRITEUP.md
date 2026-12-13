# Talent Market Scout: Design Write-up

## Architecture

The agent is a 15-node LangGraph `StateGraph` over a typed `ScoutState` (every field is documented in the
README). It runs in three phases:

- **Understand.** `intake` applies preferences saved in the Store. `assess_clarity` combines a structured
  LLM verdict with hard checks: the role is known, the location is known, and Adzuna serves the country.
- **Gather.** `plan_search` drafts a `SearchPlan`, which `review_plan` can pause on. In the fetch loop
  (`fetch_agent ⇄ tools → collect`), the model picks its `search_jobs` calls within a per-attempt budget.
  `collect` dedupes and filters by title. A conditional edge then either broadens the search (at most
  twice) or fans out to parallel `analyze_batch` nodes with `Send`.
- **Conclude.** `aggregate` computes the statistics in Python, `write_brief` gets only the wording from
  the LLM, and `remember` saves preferences the user stated.

Two decisions carry the design. First, **the LLM never does arithmetic.** It extracts fields from each
posting: relevance, title, skills, and pay if the text states it. Python computes every count, quartile,
share, confidence tag and the outlook, and turns them into numbered facts. The brief model has to cite
fact IDs, and a grounding check replaces any sentence containing a number that isn't in the facts it
cites. Second, **the tool writes to state.** `search_jobs` returns a `Command` that merges full postings
into state and gives the model only a one-line summary, so the model steers the search without hundreds of
job descriptions in its context. State holds plain dicts so checkpoints serialize cleanly. Append-only
reducers let parallel tool calls and batches write safely, and they feed the run notes directly.

## Human-in-the-loop

There are two `interrupt()` pauses on a checkpointed thread (`InMemorySaver`, also known as `MemorySaver`),
resumed with `Command(resume=...)`:

1. **`clarify`** shows 1–3 questions, adds the answers to `qa_log` and routes back to `assess_clarity`.
   The loop is deliberate: a vague answer is reassessed, so the agent either asks a sharper question or,
   after two rounds, proceeds on assumptions it states in the brief. If there's still no searchable role
   or supported country, the run ends at `cannot_search` with an explanation.
2. **`review_plan`** shows the search plan. The user approves it or sends JSON edits, which are validated
   against `SearchPlan`; an invalid edit keeps the original plan and logs why.

`interrupt()` re-runs its node on resume, so neither node does any work before it pauses.

## Failure modes

- **Skills are under-counted.** Adzuna truncates job descriptions, so requirements listed late are
  missed. The rankings are more reliable than the percentages.
- **The outlook measures demand, not supply.** A niche role with few postings is rated "Favourable" even
  when talent is scarce; only its Low confidence tag signals that.
- **Pay-period inference is a heuristic.** It can misread an unusually low annual salary as monthly. The
  brief reports how many values were inferred.
- **The title filter can drop real matches** that use abbreviations the planner didn't list, such as
  "SDE".
- **Broadening the area** pulls in postings from outside the requested location. The brief says so but
  doesn't split the figures.
- **"Total listings"** is the largest count from any single query, not a deduplicated market size.

## What's next

1. Fetch full descriptions for a sample of postings, where the sites' terms allow, to fix skill
   under-counting and measure how large the bias is.
2. Add a supply signal, such as licensed counts of candidate profiles, so the outlook compares talent
   with demand.
3. Add a persistent checkpointer and a small web UI, so a CSM can start a run, leave, and resume at the
   pause later.
4. Build a regression set of about 20 role/location pairs with recorded API responses, to catch drift when
   prompts or models change.
