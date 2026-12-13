# Talent Market Scout: Design Write-up

## Architecture

The agent is a 15-node LangGraph `StateGraph` over a typed `ScoutState` (fields in the README),
in three phases. **Understand:** `intake` applies preferences saved in the Store, and `assess_clarity` pairs
a structured LLM verdict with hard checks (role, location, supported country). **Gather:** `plan_search`
drafts a `SearchPlan`; in the fetch loop (`fetch_agent ⇄ tools → collect`) the model chooses its
`search_jobs` calls within a budget; `collect` dedupes and filters by title, then a conditional edge either
broadens the search (at most twice) or fans out to parallel `analyze_batch` nodes with `Send`.
**Conclude:** `aggregate` computes the statistics in Python, and `write_brief` asks the LLM only for wording.

Two decisions carry the design. **The LLM never does arithmetic.** It extracts each posting's relevance,
title, skills and stated pay; Python computes every count, quartile, confidence tag and the outlook as
numbered facts. The brief must cite fact IDs, and a grounding check replaces any sentence whose numbers
aren't in the facts it cites. **The tool writes to state.** `search_jobs` returns a `Command` that merges
full postings into state and gives the model a one-line summary, so posting text never floods its context.

## Human-in-the-loop

Two `interrupt()` pauses run on a checkpointed thread (`InMemorySaver`, i.e. `MemorySaver`) and resume with
`Command(resume=...)`. **`clarify`** asks 1–3 questions, records the answers and loops back to
`assess_clarity`, so a vague answer gets a sharper follow-up; after two rounds the agent proceeds on
assumptions it states in the brief, or stops at `cannot_search` if no supported market exists.
**`review_plan`** lets the user approve the search plan or send JSON edits, which are validated against
`SearchPlan`. Because `interrupt()` re-runs its node on resume, neither node does any work before pausing.

## Failure modes

- **Skills are under-counted.** Adzuna truncates descriptions, so rankings beat percentages.
- **The outlook measures demand, not supply**, so a niche role can rate "Favourable" while talent is scarce.
- **Pay periods are inferred heuristically** and can misread a very low annual salary as monthly.
- **The title filter misses abbreviations** the planner didn't list, such as "SDE".
- **Broadening the area** mixes in postings from outside the requested location.
- **Free-tier limits.** For zero LLM cost it runs on Gemini's free tier, throttled to 5 calls a minute and
  capped at the newest 120 postings, so large markets are sampled; back-to-back runs can exhaust the daily
  quota and force rule-based fallbacks.

## What's next

1. Fetch full descriptions for a sample of postings, to measure and fix skill under-counting.
2. Add a supply signal (licensed candidate-profile counts) so the outlook weighs talent against demand.
3. Add a persistent checkpointer and a web UI so a CSM can resume a paused run later.
4. Build a regression set of ~20 role/location pairs with recorded API responses to catch drift.
