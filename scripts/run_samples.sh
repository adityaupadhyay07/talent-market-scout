#!/usr/bin/env bash
# Regenerates the two sample runs in samples/. Needs a filled-in .env.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Clear request: no clarifying pause; plan auto-approved.
scout run "Data Analyst, Bangalore" --auto-approve-plan --out samples/data-analyst-bangalore

# 2. Ambiguous request: triggers the clarifying pause, then the plan-review pause.
scout run "Engineer, Texas" --answers-file samples/engineer-texas.answers.json --out samples/engineer-texas
