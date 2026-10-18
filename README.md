# Cost Architect

The Monte Carlo engine that turns a workload archetype plus a volume into a
token estimate, and the nightly refit that calibrates those archetypes from
harvested telemetry.

The engine reports **token counts and relative token weights only**. There
are no currency amounts anywhere, and that is enforced structurally:
`schemas/estimate_report.schema.json` sets `additionalProperties: false` at
every level, so a report carrying a field such as `estimated_cost_usd` is
*rejected*, not ignored.

## Structure

- `engine/` — pure, network-free, file-IO-free Monte Carlo simulation.
  `engine/cli.py` and `engine/model_profiles.py` are its only I/O boundary.
- `refit/` — fits archetype distributions from the telemetry CSVs.
- `telemetry/` — harvested telemetry as CSV, plus `harvest.md` (the standard
  schema and how to produce it from vendor-native logs).
- `archetypes/` — one YAML file per archetype: the fitted (or seeded)
  distributions, their provenance, and hand-authored routing knowledge.
- `archetype_map.yaml` — the versioned **project → archetype** map. See below;
  without it the calibration loop calibrates nothing.
- `model_profiles/` — per-model context windows and relative token weights,
  with per-field provenance (`published` / `inferred` / `seeded`).
- `schemas/` — the estimate report contract.
- `tests/` — the suite, including `tests/test_end_to_end.py`, which runs the
  whole loop on production-shaped data.
- `.github/workflows/nightly-refit.yml` — the 07:00 UTC refit.

## Produce an estimate

```sh
.venv/bin/python -m engine.cli \
  --task archetypes/agentic_coding_medium_repo.yaml=claude-sonnet-4 \
  --runs-per-day 6 --active-users 4 --working-days 20 \
  --trials 2000 --seed 42 \
  --out report.json
```

Repeat `--task PATH=MODEL_ID` to compare models or combine archetypes; the
model is part of the task id, so two models on one archetype produce two
nodes rather than silently collapsing into one.

The report carries a `rollup` (the whole period) **and** a `per_run` block at
single-run volume. Those two spreads are very different on purpose: a period
total is the **sum of N independent runs**, so run-to-run noise averages out
and the period P80/P50 collapses toward 1 while the per-run ratio stays wide.
Quote the per-run range when you are talking about one session and the period
range when you are talking about a month — they are not the same number
scaled.

The report also states, in `limitations`, what it cannot tell you — most
importantly that period percentiles reflect run-to-run variation only and do
not model uncertainty in the fitted parameters themselves, so a period P80 is
tighter than the evidence justifies, above all for a `seeded` archetype.

## Run the tests

```sh
.venv/bin/python -m pytest -q
```

`.venv/bin/pip` has a stale shebang; use `.venv/bin/python -m pip` instead.

## The calibration loop

```
instrumented projects
   │  OTel GenAI spans, tagged [TRACE_META] project=<name>
   ▼
Application Insights ──05:00 UTC──► gateway Worker (separate repo)
                                      normalize → commit CSV
                                      into this repo's telemetry/
   │
   ▼  07:00 UTC, .github/workflows/nightly-refit.yml
refit/refit.py ──archetype_map.yaml──► archetypes/*.yaml  (committed back)
   │
   ▼
engine/cli.py → estimate_report.json
```

Preview what the refit would write, without writing anything:

```sh
.venv/bin/python refit/refit.py --dry-run --archetype-map archetype_map.yaml
```

### `archetype_map.yaml` is load-bearing

Harvested telemetry's `archetype` column holds **project names**
(`billing`, `claims-portal`), because that is what the `[TRACE_META]
project=` marker carries. The archetype library uses different names
(`agentic_coding_medium_repo`). The two namespaces are disjoint, and this map
is the only thing joining them. **Every instrumented project needs an entry.**
A tag with no entry — and which does not already name a file in
`archetypes/` — is reported by name with its run count and calibrates
nothing. It is never silently dropped.

It ships with `projects: {}`, so until entries are added a perfectly healthy
harvest calibrates nothing.

## Status: what is and is not connected

- **No real telemetry has been ingested.** Application Insights credentials
  do not exist yet, so every archetype in `archetypes/` is `provenance:
  seeded` — hand-authored priors, not fits. The loop is correct and ready;
  it has not been run against live data.
- **Work context is now a first-class sidecar.** `telemetry/context.py`
  normalizes turn-level context rows that record the active workspace, work
  item, expected Copilot account and observed Copilot account. That gives us
  the attribution layer needed to flag account mismatches without ever
  corrupting the token CSV that refit consumes.
- **The harvester's KQL query has never matched a live row.** It reads the
  `[TRACE_META]` marker from `gen_ai.output.messages` — the model's *reply* —
  while the marker is embedded in what the caller *sends*. Confirm the field
  before trusting any harvested CSV; the runbook has the read-only query.
- **Nothing connects the Accelerator-hosted Cost Architect persona to
  `engine/cli.py`.** `engine/cli.py` is a local process with no network
  surface, and the persona has no way to invoke it. The hosted half (form →
  personas → transcript) and the local half (archetypes → engine → report)
  are two disconnected systems today. The new work-context sidecar solves
  attribution and account-mismatch tracking, but it does not in itself close
  this simulation gap. Closing it is an unresolved design question, not a
  configuration step — supplying credentials does not close it.

## Deploying the gateway

The Worker that harvests telemetry and serves the public estimate form lives
in the **cost-architect-gateway** repo. Its operator runbook —
prerequisites, the three `wrangler.jsonc` vars, all ten secrets, the deploy
gate, the smoke tests, and the first-harvest KQL confirmation — is
`worker/README.md` in that repo.
