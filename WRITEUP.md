# Talent Market Scout: Design Write-up

## Architecture

The agent is a 15-node LangGraph `StateGraph` over a typed `ScoutState`. Its control flow has three phases.

**Understand.** `intake` applies remembered preferences from the long-term Store. `assess_clarity` returns a
structured `ClarityAssessment`, which I combine with hard checks: a role is known, a location is known, and
the country is one the jobs API serves.

**Gather.** `plan_search` produces a `SearchPlan`, which `review_plan` can pause on. The fetch loop is
`start_fetch → fetch_agent ⇄ tools → collect`. The model chooses its `search_jobs` calls within a
per-attempt budget. `collect` deduplicates and title-filters the results. A conditional edge then either
sends the run to `broaden`, which loops back into the fetch loop at most twice, or fans out to parallel
`analyze_batch` nodes using `Send`.

**Conclude.** `aggregate` computes every statistic in Python. `write_brief` asks the LLM only for wording.
`remember` saves explicitly stated preferences.

The most important decision was to **keep arithmetic out of the model**. The LLM returns per-posting fields:
relevance, normalized title, skills, and pay only if the text states it. Python then computes the counts,
quartiles, shares, confidence tags and outlook, and turns them into numbered *facts*. The brief model must
cite fact IDs. A grounding check compares every number it writes against the cited facts and swaps in the
computed text when a number can't be traced. This is how "every number traces back to real postings" is
enforced rather than hoped for.

The second decision was to have the **tool write to state**. `search_jobs` returns a `Command` that merges
full postings into `state.postings` and gives the model only a one-line summary. The model still decides
which titles, pages and date windows to search, but hundreds of descriptions never pass through its
context.

State values are plain dicts, which keeps checkpoints portable. Append-only reducers (`qa_log`,
`fetch_log`, `batch_results`, `assumptions`, `warnings`) let parallel branches and tool calls write
safely, and they make up the run notes directly.

## Human-in-the-loop

There are two pauses, both using `interrupt()` with a `MemorySaver`-style checkpointer keyed by
`thread_id`.

1. **`clarify`** pauses with 1–3 questions. When resumed with `Command(resume=answers)`, it appends the
   answers to `qa_log` and routes back to `assess_clarity`. That loop is deliberate: a vague answer
   ("not sure") is re-assessed, so the agent either asks a sharper question or, after
   `SCOUT_MAX_CLARIFY_ROUNDS`, proceeds on the assumptions the model stated, which are recorded in the
   brief. If there is still no searchable role or supported country, the graph ends at `cannot_search`
   with an explanation instead of searching for nonsense.
2. **`review_plan`** shows the search plan. The user can approve it or send a JSON edit. Edits are
   validated against the `SearchPlan` schema; an invalid edit keeps the original plan and logs why.

Because `interrupt()` re-runs its node on resume, both pause nodes do no work before the interrupt.

## Failure modes (honest)

- **Skill counts are under-counted.** Adzuna returns truncated descriptions, so requirements listed
  late in a posting are missed. The rankings are more trustworthy than the percentages.
- **The outlook is a demand-side estimate.** Postings measure demand, not talent supply. A niche role
  with few postings is rated "Favourable" even when the talent is genuinely scarce. The low confidence
  tag is the only guard.
- **Pay-period inference can misclassify** an unusually low annual salary as monthly. The thresholds are
  per currency and the count of inferred values is reported, but they are heuristics.
- **The title filter can drop real matches** whose title uses a word the planner didn't list (for
  example, "SDE" for "Software Engineer"). The planner is asked for common variants; abbreviations are the
  usual misses.
- **Broadening to a wider area** mixes in postings from outside the requested location. The brief says
  so, but doesn't split the figures.
- **"Total listings"** is the largest single-query count from the API, not a deduplicated market size.

## What's next

1. Fetch full descriptions for a sample of postings, from employer pages where their terms allow, to fix
   skill under-counting, and measure the bias against the truncated data.
2. Add a supply signal (for example, candidate-profile counts from a licensed source) so the outlook
   reflects talent relative to demand, not just demand.
3. Add a persistent `SqliteSaver` checkpointer and a small web UI, so a CSM can start a run, leave, and
   resume at the pause later.
4. Add a regression set of about 20 role/location pairs, with saved API responses, to track drift in
   relevance precision and skill extraction when prompts or models change.
5. Add live FX rates and per-area breakdowns when the search has been broadened.
