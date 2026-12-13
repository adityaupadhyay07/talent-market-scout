# Sample runs

Each run folder contains `brief.json`, `brief.md` and `transcript.json` (the pauses and the replies given).

| Folder | Request | What it shows |
|---|---|---|
| `data-analyst-bangalore/` | `Data Analyst, Bangalore` | A clear request that goes straight through, with no clarifying pause |
| `engineer-texas/` | `Engineer, Texas` | An ambiguous request that triggers the clarifying pause, then the plan-review pause |

To generate them, use live API keys in `.env`:

```bash
scripts/run_samples.sh
```

The replies for the ambiguous run are in `engineer-texas.answers.json`, so the run can be reproduced.

The web app (`streamlit_app.py`) lists every `samples/*/brief.json` under **Or open a finished brief**, so
visitors can read a brief instantly without using a run.
