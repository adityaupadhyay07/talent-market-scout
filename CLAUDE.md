# Talent Market Scout

LangGraph + LangChain agent: hiring request → clarifying pause → search plan (optional review pause) →
model-driven Adzuna tool calls → dedupe/filter → broaden (≤2) → parallel `Send` batch analysis →
deterministic stats → LLM narrative grounded on computed facts → JSON + Markdown brief.

## Stack
Python 3.11+, langgraph 1.x, langchain 1.x (`init_chat_model`, provider set by `SCOUT_MODEL=provider:model`),
httpx, pydantic v2, SQLite Store for preferences. Default LLM is Gemini on the free tier (zero cost), with a
per-model request throttle (`SCOUT_LLM_RPM`).

## Commands
- Install: `pip install -e ".[google,dev]"` (Gemini; `.[anthropic]` / `.[openai]` for other providers)
- Run: `scout run "Data Analyst, Bangalore"` (see README for flags)
- Graph: `scout graph`
- Tests: `pytest` (fully offline; fakes in `tests/conftest.py`)
- Samples: `scripts/run_samples.sh` (needs `.env`)
- Web app: `pip install -e ".[google,web]"` then `streamlit run streamlit_app.py` (deploys to Streamlit
  Community Cloud from `requirements.txt`; secrets template in `.streamlit/secrets.toml.example`)

## Hard constraints
- The LLM never produces statistics. All numbers come from `stats.py`; narrative numbers must pass
  `statement_is_grounded` against cited facts.
- Adzuna `salary_is_predicted` salaries are never treated as disclosed pay.
- Graph state holds JSON-friendly dicts only (rehydrate with `Model.model_validate`), so checkpoints serialize.
- Nodes containing `interrupt()` must do no side effects before the interrupt (they re-run on resume).
- Every LLM node needs a non-LLM fallback; the run must finish with a brief or an explanatory note.
- Never commit `.env` or the assessment document.
- Posting text is untrusted: it reaches a prompt only through the untrusted-data framing, every extracted
  value passes the evidence checks in `guards.py`, and every value rendered to Markdown goes through
  `md_escape`. Never log or store a request URL unredacted (Adzuna's key is a URL parameter).
- Never send exclusion words to the jobs API. Adzuna's `what_exclude` drops any ad containing any single word
  (excluding "Data Engineer" once emptied a Data Analyst search); exclusions filter titles locally in `collect`.
- Stay inside free-tier LLM limits: every model call goes through the rate limiter in `llm.py`, and LLM
  calls scale with batches, never with individual postings.
- Web app: logic lives in `web.py`, which never imports Streamlit, so it stays unit-testable;
  `streamlit_app.py` only lays out the page. Every value placed in page HTML goes through `web._e`. Each run
  counts against `RunGate` unless the session was unlocked by password. Never commit
  `.streamlit/secrets.toml`.

## Conventions
- Prompts live only in `prompts.py`. Thresholds live as named constants in `stats.py` with a comment.
- New edge cases get a test in `tests/test_graph.py` using the fakes.
- US spelling.
