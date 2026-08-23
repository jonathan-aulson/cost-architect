# Cost Architect — Survey Findings (2026-08-23)

Spec input for `2026-08-23-cost-architect-operational.md`. Every finding below was
verified by execution, not inferred from reading code. Commands are reproducible
from the `cost-architect` repo root with `.venv/bin/python`.

## System inventory

Three repos:

| Repo | Contents | State |
|---|---|---|
| `cost-architect` | Monte Carlo engine, refit/calibration, telemetry normalizers, 4 seeded archetypes, nightly Action | 22 tests pass |
| `cost-architect-gateway` | CF Worker (Durable Object per estimate + cron harvester) + Pages form, ~1,400 LOC TS | Zero tests, never deployed |
| `cost-architect-archetypes` | Byte-identical copy of `archetypes/` | One commit, no sync mechanism |

`telemetry/` contains zero CSVs — the calibration loop has never run against real data.

## Missing components

The overview names five components. Two do not exist in any repo, one is unreachable:

- **The two personas** (Cost Architect, Calibration Judge) live only in the Accelerator
  platform. Unversioned, untested, unspecified. `ui/app.js:80-104` probes four different
  response shapes defensively — a symptom of a contract nobody wrote down.
- **The Model Profile Data Product** does not exist. `model_profiles` appears only in
  test fixtures and `engine/sample_input.json`. No estimate can be run for any model
  other than the one hardcoded example.
- **The engine has no callable surface.** `simulate()` is a library plus a stdin script.
  Nothing serves it.

## Verified defects

### F1 — `fit_beta` crashes the nightly refit (critical)

`refit/refit.py:253` divides by a weighted variance with no zero guard, though
`fit_lognormal` (`:228`) and `fit_negbinom` (`:236-239`) both guard it.

```
fit_lognormal, zero-variance input: {'sigma': 3.16e-05}      # guarded
fit_negbinom,  zero-variance input: {'r': 15.0, 'p': 0.833}  # guarded
fit_beta,      any constant rate  : ZeroDivisionError
fit_beta,      all-zero rates     : {'a': 2.23e+31, 'b': 2.23e+37}
```

Guaranteed to trigger: open question I5 confirms retries are never tracked, and
`worker/src/normalize.ts` hardcodes `retry_of: null`, so `retry_rate` is identically
0.0 for every harvested run. A realistic 60-run `run_refit()` died at this line.

### F2 — Refit destroys hand-authored archetype knowledge (critical)

Measured across the seeded→calibrated transition on `agentic_coding_medium_repo`:

```
provenance : seeded -> calibrated
LOST top-level keys: ['routing_assumption']
LOST fitted keys   : ['reasoning_multiplier']
scope_tags before  : ['agentic','coding','repo-size:medium','model:claude-sonnet-4']
scope_tags after   : ['claude-sonnet-4']
```

The moment an archetype earns enough data to be trustworthy, it loses its reasoning
modelling and its routing guidance.

### F3 — Tornado sensitivity is wrong two ways (critical)

**F3a — noise floor.** `first_turn_input` is absent from `FACTOR_NAMES`
(`engine/simulate.py:95-105`), so it stays stochastic in every one-at-a-time run.
Adding it collapses every other factor by ~10×:

| Factor | Shipped share | With `first_turn_input` held fixed |
|---|---|---|
| turns_per_run | 0.6144 | 0.5176 |
| runs_per_day | 0.0588 | 0.0033 |
| cache_hit_rate | 0.0488 | 0.0022 |
| working_days | 0.0435 | 0.0023 |

Everything below rank 1 in the shipped output is noise.

**F3b — cache-invariant objective.** The sensitivity target is raw total tokens, which
is exactly invariant to `cache_hit_rate` because the three input classes partition
`input_t` (`engine/simulate.py:247-250`):

```
cache_hit_rate=0.0  grand_total=67,800   uncached=47,250
cache_hit_rate=0.5  grand_total=67,800   uncached=23,625
cache_hit_rate=0.9  grand_total=67,800   uncached= 4,725
```

The glossary calls cache hit rate "a major cost lever… up to 4x". The tornado cannot
see it. Fix requires a cost-weighted objective.

### F4 — Reasoning tokens are double-counted on calibrated archetypes (critical)

`refit/refit.py:160,174` fits `output_per_turn` from `output + reasoning`.
`engine/simulate.py:252-270` treats `output_per_turn` as the pre-reasoning base and
multiplies by `reasoning_multiplier`. Every calibrated reasoning archetype overstates
output by the multiplier (seeded medium-repo prior has mean ≈1.57, so ≈57%).

### F5 — `task_multiplier` is silently ignored (moderate)

`engine/archetype_loader.py:96` emits `task_multiplier`; `simulate()` reads only
`volume`. Passing `task_multiplier=99` yields 1×.

### F6 — Unbounded telemetry growth (moderate)

The harvester commits one CSV per source per night forever; `load_telemetry`
(`refit/refit.py:79-84`) reads every file before filtering to 90 days.

### F7 — Gateway untested and undocumented (moderate)

Zero tests in `cost-architect-gateway`. `worker/README.md` is referenced by the repo
README but does not exist. A2A wire format and App Insights schema both unverified
against live systems (open questions I6, I3).

### F8 — Archetype mirror will drift (moderate)

`cost-architect-archetypes` is byte-identical today with no sync mechanism. The nightly
workflow writes only to `cost-architect` and its closing comment claims the Data Product
auto-crawls this repo, contradicting the mirror's existence.

### F9 — Headline empirical claims are unsourced (documentation)

The overview's 1000×, 30×, and 0.39-correlation claims have no data, notebook, or
analysis in any repo — they appear only as restatements in YAML comments. The document
asserts these can be proven "empirically rather than guess at".

## External blockers (cannot be closed from this keyboard)

- **I1/I2** — Application Insights App ID + read-only API key. The single biggest blocker
  to real calibration data.
- **I3** — the harvester's KQL query has never run against a live row.
- **I6** — the A2A message format has never been exercised against the real personas.
- **I7** — the Gateway has never been deployed; no public URL exists.
- **D5** — no decision on which GitHub credential the harvester commits with.

---

# Round 2: Adversarial review findings (2026-08-23)

Three adversarial reviews were run against plan v1. Findings below are the ones
verified by execution. These supersede parts of plan v1.

## R1 — Volume is modelled as N x one run, not the sum of N iid runs (CRITICAL)

`engine/simulate.py::_run_graph` computes `task_totals = run_result[cls] * task_mult`.
One random draw is *scaled* by the run count, so relative dispersion is invariant to
volume. Measured on `agentic_coding_medium_repo`, `input_uncached`:

```
runs=   1  p50=        28,207  p80/p50=2.4408
runs=  10  p50=       282,065  p80/p50=2.4408
runs= 100  p50=     2,820,654  p80/p50=2.4408
runs= 480  p50=    13,539,138  p80/p50=2.4408
TRUE (sum of 480 iid runs)  p50=21,083,639  p80/p50=1.0469
```

Every multi-run estimate has an understated P50 (~1.56x) and a badly overstated P80.
The business spec leads with P80. **USER DECISION: fix by summing N iid runs.**

## R2 — Reasoning-token convention is inconsistent across the codebase (CRITICAL)

- `telemetry/harvest.md:17-18` declares `output` INCLUDES reasoning, `reasoning` is a
  breakout of it.
- `telemetry/normalize.py::normalize_claude_code` sets `output = usage.output_tokens`
  (includes reasoning) and `reasoning = usage.thinking_tokens` — **a field the Anthropic
  API does not emit**, so reasoning is always null for this source.
- `telemetry/normalize.py::normalize_copilot_cli` sets `output = completion_tokens -
  reasoning_tokens` (excludes reasoning) — contradicts harvest.md.
- gateway `worker/src/normalize.ts` does neither subtraction.
- `refit/refit.py` then computes `total_output = output + reasoning`, and
  `engine/simulate.py` treats `output_per_turn` as the pre-reasoning base and multiplies
  by `reasoning_multiplier`.

**USER DECISION: `output` = base (excluding reasoning), `reasoning` separate.** All four
sites must be made to agree. Because Anthropic does not break thinking out of
`output_tokens`, reasoning is UNOBSERVABLE for Claude sources — `reasoning_multiplier`
must therefore join `CONDITIONAL_FEATURES` and be carried forward, not fitted to 1.0.

## R3 — Harvested archetype namespace is disjoint from `archetypes/` (CRITICAL)

`worker/src/normalize.ts` sets `archetype: trace.project` from the `[TRACE_META]
project=` marker, yielding project names (`billing`), never archetype names
(`agentic_coding_medium_repo`). `refit.py::run_refit` groups on that column and writes
`archetypes/<value>.yaml`, so the loop can never calibrate a shipped archetype. Rows with
a null tag are silently dropped by `.dropna()` and the nightly Action reports
`changed=false` while doing nothing.

Additionally `worker/src/appinsights.ts::DEFAULT_KQL_QUERY` reads the marker from
`gen_ai.output.messages` (the model's completion) rather than the input messages.

**USER DECISION: add a versioned in-repo project->archetype mapping file; unmapped
projects must be reported loudly, never silently dropped.** KQL field to be confirmed
against the live resource.

## R4 — Approval gate fails open (CRITICAL)

`worker/src/estimate-session.ts`: any truthy `approval_gate` that is not the exact string
`"human_review_required"` maps to `"auto_approved"`. A judge returning `"rejected"`,
`"blocked"`, or `"needs_revision"` renders the green "Auto-approved" banner. Open question
I6 states the wire format is unverified, so vocabulary drift is the expected case.
Fix: allow-list `"auto_approved"` only; everything else -> review.

Related: `worker/src/a2a.ts` returns `json?.result ?? json`, so a JSON-RPC **error
envelope** (which returns HTTP 200) is passed through as if it were an estimate.

## R5 — Harvester failure is structurally undetectable (HIGH)

`worker/src/harvester.ts` swallows both source errors; `runHarvest` always resolves
`{committed: []}`. `index.ts` calls it via un-awaited `ctx.waitUntil`, and
`POST /api/harvest` returns 200 when both sources threw. Zero rows, a 401, and the
shipped placeholder `GITHUB_ORG: "your-org-slug"` are byte-identical outcomes.
Re-running overwrites: path is `telemetry/appinsights_${today}.csv` committed with the
existing sha, so a second run replaces the first file with a different 24h window and
permanently loses non-overlapping rows.

## R6 — `run_id` collapses to empty string for App Insights rows (HIGH)

`worker/src/normalize.ts`: `String(row.convId ?? row.operation_Id ?? crypto.randomUUID())`.
KQL `tostring()` of an absent dynamic key returns `""`, not null, so `??` never fires.
Every uncorrelated span joins one fake run. Also `turnCounters` is scoped to one nightly
batch, so a conversation crossing the cron boundary produces duplicate turn indices.

## R7 — Overflow makes the estimate go DOWN (MEDIUM)

`_simulate_task_runs`: `active = (t < turn_count) & (~truncated)` — once a trial
overflows, remaining turns are never billed. Confirmed on `agentic_coding_large_repo`:

```
ctx=1B (unbounded)   mean tokens/run= 817,716   overflow_rate=0.00
ctx=1M  Sonnet-5     mean tokens/run= 817,716   overflow_rate=0.00
ctx=200K Haiku-4.5   mean tokens/run= 797,703   overflow_rate=0.01
```

Directionally wrong (overflow triggers compaction and costs more), though the magnitude
at shipped archetype parameters is ~2%, not the 5x an earlier example suggested. Poisons
model comparison, which is the Model Profile data product's whole purpose.

## R8 — Tornado one-at-a-time estimator is noisy (MEDIUM)

`_sample_factor` estimates a "fixed" factor's median from a **fresh random sample on
every call**, and `tool_result_size`/`cache_hit_rate`/`output_per_turn` are re-sampled
inside the turn loop. Held-"fixed" values jitter 3-7% turn to turn. It also draws
`max(size, 2000)` samples, desynchronising the RNG between baseline and factor runs so
comparisons are unpaired.

## R9 — Environment defects that break plan v1 on its first command (CONFIRMED)

- No bare `python` on PATH. System `python3` lacks pandas and scipy.
- `.venv/bin/pip` is broken: stale shebang pointing at
  `/home/jonathan-aulson/projects/token-est-agent/cost-architect/.venv/bin/python3`
  (a previous location of this repo). Only `.venv/bin/python -m pip` works.
- `.venv/` is gitignored, so a git worktree has NO venv — worktree isolation would break
  every Python task.
- `npm test` script does not exist yet. `npx tsc --noEmit` currently passes ONLY because
  `tsconfig.json` limits `include` to `src/**/*.ts`.
- Git is clean and ready in both repos; no hooks; network works for pip and npm.

## R10 — Defects plan v1 would have introduced

- Task 6's `test_volume_actually_scales_the_estimate` asserts exact linearity, permanently
  locking in R1.
- Per-profile `token_weights` (`weights = model_profile.get("token_weights") or
  token_weights`) silently overrides the caller's argument once real profiles ship.
- Carrying forward arbitrary `fitted` keys crashes
  `engine/archetype_loader.py::load_archetype_task_fields`, which whitelists field names
  via `_KNOWN_TASK_FIELDS`.
- `engine/cli.py`'s `task_id = path.stem` collides when two models share one archetype
  (the doc's own Bid example), silently dropping one model.
- Task 10 edits the same two files as Tasks 1-3; it is NOT independent.
- Line-number citations go stale as soon as Task 1 inserts a constant.

## R11 — Business-spec promises left unfulfilled (MEDIUM)

The doc requires all of these to be visible; `ui/app.js` renders none: the P80 headline
("we lead every report with this"), the seeded/calibrated provenance split, the drift
flag, overflow and long-context-threshold rates, and the tornado's top factors. The doc
also requires assumptions shown BEFORE the numbers.

## R12 — KS drift test fires spuriously on any atom-at-zero rate (MEDIUM)

`_check_drift` runs `stats.kstest` against continuous CDFs. Two samples from the *same*
mostly-zero distribution: `KS D=0.800 p=7.8e-42 -> drift flagged`. Carrying `retry_rate`
forward masks it, but the moment retries ARE observed, drift is flagged nightly forever.

---

# User decisions (2026-08-23)

| # | Decision | Choice |
|---|---|---|
| D-A | Volume aggregation | **Fix it — sum N iid runs.** Report per-run AND per-period ranges so the 30x per-run story stays true where it applies. |
| D-B | Reasoning convention | **`output` = base excluding reasoning; `reasoning` separate.** Fix harvest.md, both Python normalizers, and normalize.ts to agree, with a cross-repo fixture test. |
| D-C | Archetype tagging | **In-repo versioned project->archetype mapping file.** Unmapped projects reported loudly, never silently dropped. |
| D-D | Model profiles | **User to supply the real model list in use at Allata.** Interim: ship profiles covering models currently referenced by repo artifacts plus the current Claude family. |
| D-E | Scope of "fully operational" | User supplies App Insights credentials, persona A2A endpoints, and a deployed URL TODAY. Target is every component correct AND the loop proven end-to-end against REAL data. |

---

# Round 2b: Findings from applying plan v1 to a scratch repo and running it

The reviewer applied Tasks 1-10 verbatim and executed them. All CONFIRMED unless noted.

## R13 — Plan v1's Task 2 BREAKS an existing test

`tests/test_refit.py::test_stable_archetype_has_no_drift` fails (`1 failed, 21 passed`),
and the failure persists through Task 10 (`1 failed, 58 passed`). Cause: when a feed
reports no thinking tokens, `reasoning_multiplier` is identically 1.0, and
`fit_beta_scaled` yields `{a: 0.001, b: 999.999, low: 1.0, high: 2.0}` whose
`cdf(1.0) = 0.0`, so `kstest` returns `D=1.0, p=0.0` -> drift unconditionally true.
Since `normalize.ts` sets reasoning null (->0) and `normalize_vscode` hardcodes None,
**every archetype fitted from the primary production feed would report drift nightly**
while overwriting the seeded reasoning prior with "no reasoning ever". Confirms that
`reasoning_multiplier` must join `CONDITIONAL_FEATURES` (user decision D-B).

## R14 — Plan v1's Task 4 does NOT remove the tornado noise floor

Instrumented with ALL 12 factors fixed (conftest fixture, 4000 trials):

```
baseline variance          = 3.89045e+14
ALL-factors-fixed variance = 1.60852e+11   (0.04% of baseline) <- residual noise floor

  runs_per_day      rank= 1 share=0.5478      working_days     rank= 8 share=0.0030  <- literal 20
  turns_per_run     rank= 2 share=0.2239      tool_result_size rank= 9 share=0.0021
  active_users      rank= 3 share=0.1597      tools_tokens     rank=10 share=0.0016
  output_per_turn   rank= 4 share=0.0397      system_tokens    rank=11 share=0.0015
  reasoning_mult    rank= 5 share=0.0118      first_turn_input rank=12 share=0.0014
  retry_rate        rank= 6 share=0.0041
  cache_hit_rate    rank= 7 share=0.0034
```

Ranks 8-12 sit at or below the all-fixed noise floor. `working_days` is a literal
constant and cannot contribute variance, yet outranks four real factors. Two causes plan
v1 missed:
- `engine/simulate.py` `retried = rng.random(trials) < retry_rate` stays stochastic even
  when `retry_rate` is held fixed.
- `_sample_factor` estimates the held-fixed value as the median of a **fresh 2000-draw
  sample on every call**, so it differs per call and desynchronises the RNG stream,
  making baseline and factor runs unpaired.

Also `sum(variance_vs_baseline) = 0.212` — the OAT sweep explains only 21% of baseline
variance, and `normalized_share` renormalizes that 21% to 100%, which reads to a user as
"these factors explain everything".

**Key insight:** even under the cost-weighted objective, `cache_hit_rate` lands at rank 7
(0.34%). A variance decomposition answers "what drives the RANGE"; cache hit rate drives
the LEVEL. The doc's promise ("the top factors that most affect the range") needs an
elasticity/scenario analysis alongside — or instead of — variance decomposition.

## R15 — `yaml.safe_dump` destroys every archetype comment on first calibration

```
comment lines before: 6
comment lines after : 0
```

Plan v1's premise ("never destroy a field it did not fit") is met only for
`routing_assumption` and `scope_tags`. Finding F9 notes the 1000x/30x/0.39 claims survive
only in these comments. Fix: `ruamel.yaml` round-trip mode.

## R16 — The drift test fires on stationary data (multiple comparisons)

Running plan v1's own Task 9 "operational proof" end to end:

```
drift: True   carried: ['retry_rate']   sample: 45
  turns_per_run     D=0.318 p=0.0143  <-- DRIFT      output_per_turn   D=0.130 p=0.783
  first_turn_input  D=0.358 p=0.0039  <-- DRIFT      cache_hit_rate    D=0.104 p=0.943
  tool_result_size  D=0.309 p=0.0191  <-- DRIFT      reasoning_mult    D=0.203 p=0.263
```

Every run is drawn from ONE stationary process. Three of six features flag drift at
n~22 per side. Uncorrected multiple comparisons across 6-7 features at alpha=0.05.
Needs a Benjamini-Hochberg or Bonferroni correction plus a minimum-sample gate.

Also: the fixture's `rng.integers(3, 8)` is underdispersed, so `fit_negbinom` takes its
`variance <= mean` fallback branch and "calibrated" `turns_per_run` is the fallback, not
a fit (`p = 0.8333333` exactly).

## R17 — `fit_beta_scaled`'s `high = observed_max * 1.05` is not a statistic (SUSPECTED)

Not consistent (sample max grows with n, so fitted support drifts upward every refit on
stationary data); outlier-driven; truncates the tail (Task 9 produced `high: 2.0` where
the seeded prior was `3.0`, so calibration NARROWS reasoning support and the engine can
never sample above the historical max); and breaks the drift test asymmetrically because
`_check_drift` refits `high` from older data only, so any recent value above the older
max saturates `beta.cdf` at 1.0 — upward tail drift is invisible by construction.
`weights` are also ignored for `high` but honored inside `fit_beta`.

## R18 — Task 2's reasoning ratio silently zeroes reasoning when base output is 0

`np.divide(..., out=ones, where=base_outputs > 0)` treats "base output was 0" as
multiplier 1.0 while `output_per_turn` averages the 0 in. Two turns, one pure thinking:

```
true per-turn output = 525   fitted output_per_turn = 50.0
fitted reasoning_multiplier = 1.25   engine reconstructs 62.5   -> 8.4x understatement
```

Reachable via `normalize_copilot_cli`'s `output = completion_tokens - reasoning_tokens`,
which is exactly 0 for an all-reasoning turn. On well-behaved data the estimator bias is
only +1.00%, so this is a tail defect, not a general one — but it is silent and 8x.

## R19 — Plan v1 defects, smaller

- `test_first_turn_input_is_a_ranked_assumption` is VACUOUS: it asserts membership in a
  module constant. Passes even when `first_turn_input` is absent from the task entirely.
- `test_token_weights_are_reported_and_overridable` passes vacuously — it asserts only the
  echoed dict and uses fixtures with no `token_weights`, never touching the code path that
  ignores the override.
- Task 9's `scope_tags` assertion bakes in a stale `model:claude-sonnet-4` tag while 100%
  of the calibration data is `claude-sonnet-4-6`.
- TS validator has no `additionalProperties: false` equivalent, so a persona response
  containing `estimated_cost_usd` passes the gateway — the one place the "no dollars"
  invariant could be enforced. It also skips `assumptions`, `provenance.archetypes`,
  `normalized_share`, `variance_vs_baseline`, and `nodes` entirely.
- `reportValid`/`reportErrors` are returned but NOT persisted in the transcript INSERT, so
  the reload path silently reverts to the generic empty-state message.
- `npx tsc --noEmit` does not cover `test/**` or `vitest.config.ts` (tsconfig `include` is
  `src/**/*.ts`). `resolveJsonModule` is already set — that plan step is a no-op.
- Task 10 only bounds READ time; nothing prunes, so the repo still grows forever.
- Haiku profile `long_context_threshold == context_window`, making the long-context event
  redundant with overflow for that model.
- `tool_result_size`'s marginal at t=1 absorbs `system_tokens + tools_tokens` because turn
  0 uses `first_turn_input` as its `tool_result`. Pre-existing; plan v1's test locked it in.

## Verified correct in plan v1 (do not re-check)

Every `path:NNN-MMM` line reference was accurate at HEAD. Determinism holds. The baseline
`nodes` tree is byte-identical before and after Task 4, so adding factors changes only the
tornado. The `variance_share` -> `variance_vs_baseline` rename breaks nothing. Tasks 5, 6,
7, 8, 9 tests pass as written. Task 11's gateway assertions match real `normalize.ts` /
`a2a.ts` behaviour — meaning those "failing-first" tests pass on first run.

## User decisions, round 2 (2026-08-23)

| # | Decision | Choice |
|---|---|---|
| D-F | Model profile source | **Tie to the Azure AI Foundry model catalog** — 9/10 AI Accelerator customers run on a Foundry license, so that catalog is the authoritative list. Build `scripts/sync_model_profiles.py` now; **no Foundry credential today**, so commit a hand-seeded snapshot marked `provenance: seeded` and run the sync later. `engine/` keeps reading committed YAML so it stays pure and offline. |
| D-G | Unknown profile fields | **Family defaults + explicit per-field provenance.** Map each model to a family (Claude, GPT, Llama, Mistral, ...) with documented default ratios. Stamp every field `published`, `inferred`, or `seeded`. Estimates stay runnable for any catalog model and the report shows exactly which numbers are guesses, which is what the Calibration Judge's provenance gate needs. |

## Volume-aggregation fix: validated prototype (2026-08-23)

Exact path = resample per-run outcomes with shared indices across token classes (preserves
within-run correlation); Gamma moment-match fallback above a draw budget.

```
N     exact-path p50           p80/p50   |  brute-force p50         p80/p50
   1            27,819  2.5166   |          26,908  2.4924
  10           416,177  1.3410   |         413,352  1.3683
 480        21,171,855  1.0449   |      21,050,996  1.0457

gamma fallback vs exact at N=480:
  exact: p50=21,171,855 p80=22,121,671 p95=23,046,688
  gamma: p50=21,190,923 p80=22,136,207 p95=23,035,816
```

## Scope cut for the one-day window (assistant judgment, documented)

**IN — critical path to correct numbers on real data:** volume aggregation, reasoning
convention across all four sites, `fit_beta` crash, merge-preserving refit with comment
preservation, drift multiple-comparison correction, project->archetype mapping,
run_id/turn-index/dedupe, harvester fail-loud, approval-gate allow-list,
`_KNOWN_TASK_FIELDS`, model profiles + sync pipeline + CLI + schema + report, end-to-end
proof, and the UI essentials the business spec names.

**OUT — deferred with rationale:**
- **Tornado redesign.** Only the two cheap estimator bugs get fixed (cache the fixed-factor
  median so runs are paired; make the retry Bernoulli respect a fixed `retry_rate`), plus
  an honest noise-floor disclosure so ranks below the floor are marked as such.
  `normalized_share` is dropped as misleading. A full redesign is warranted because
  variance decomposition answers "what drives the RANGE" while cache hit rate drives the
  LEVEL — the doc's "top factors that most affect the range" needs an elasticity/scenario
  analysis. That is a design conversation, not a one-day fix.
- **Bid / Budget / Governance views** — explicitly roadmap in the business spec.
- **The 1000x / 30x / 0.39 claims** — documentation sourcing, not code.

## Engine decisions made by the assistant (documented, reversible)

- **Overflow billing.** After a run exceeds the context window it will continue billing at
  capped context rather than silently dropping remaining turns, removing the perverse
  result where a smaller context window reports fewer tokens. Real harnesses compact and
  retry, which costs more, not less; capped-context continuation is the conservative
  middle. Revisit once real harness behaviour is observed.
- **`fit_beta_scaled` upper bound.** Take `high` from the existing seeded prior rather than
  `observed_max * 1.05`, which is not a consistent statistic (grows with n, outlier-driven,
  truncates the tail, and makes upward drift invisible to the KS test by construction).

---

# Round 3: Adversarial review of plan v2 (2026-08-23)

Two reviewers applied plan v2 to scratch copies and ran it. Baseline 22 passed; after
applying A1/A2/A3/A4/B2/B5 verbatim: **29 passed, 2 failed — both failures are plan v2's
own new tests.**

## PROCESS ERROR — plan v1 was destroyed

Plan v2 was written with Write, replacing v1. Tasks C1, C3, D1, E3 delegate their core
content to "plan v1" ("The schema is as specified in plan v1"), which no longer exists on
disk or in git (`docs/` was never committed). Those four tasks are empty shells. All such
content must be inlined in v3.

## N1 — Task A3 destroys cross-process determinism (CONFIRMED)

`reference_rng = np.random.default_rng(abs(hash(key)) % (2**32))` with `key = (name,
id(spec))`. Three runs of an identical script, same seed: three different md5s. Tornado
variances differ up to 3x:

```
active_users   run1 var=1.439213e+13 rank=2 | run2 var=4.670325e+12  *** DIFFERS ***
turns_per_run  run1 var=1.002635e+11 rank=3 | run2 var=6.789160e+10  *** DIFFERS ***
```

`PYTHONHASHSEED=0` does not fix it — `id()` is independently unstable. Replacing with a
literal seed restores byte-identical output. `test_simulate_is_deterministic_for_a_fixed_seed`
compares two calls IN ONE PROCESS, so it passes and hides this entirely.

## N2 — `median_cache` keyed on `id(spec)` aliases silently (CONFIRMED mechanism)

`id()` of a freed dict is reused, and `_resolve_spec` builds a throwaway dict per literal.
Tight loop: 4998/5000 mismatches, 2 cache entries for 5000 distinct specs. Latent at
engine level (numpy allocations perturb the freelist) but silent and wrong-by-aliasing.
**Fix for N1+N2: key on spec CONTENT (canonical JSON), derive the reference seed from the
run seed.**

## N3 — Task B2 makes R18 WORSE (CONFIRMED)

On B2 Step 1's own cited case (base 100/0, reasoning 0/950):

```
fitted output_per_turn = 50.0     fitted reasoning_mult = 1.0
engine reconstructs    = 50.0     true per-turn output  = 525.0
understatement = 10.50x   (v1 was 8.4x)
```

Excluding the zero-base turn from the MULTIPLIER without also excluding it from
`output_per_turn` removes the only partial compensation. Steps 1 and 3 are mutually
unsatisfiable. **Fix: exclude zero-base turns from BOTH statistics, or model them
explicitly.**

## N4 — Task A2's test is unreachable by arithmetic (CONFIRMED, both reviewers)

Billing at capped context is by construction <= billing uncapped, so
`small >= unbounded * 0.95` cannot hold for any workload that also satisfies
`small_rate > 0.5`. Measured after A2 on `agentic_coding_large_repo`:

| ctx | before A2 | after A2 | unbounded |
|---|---|---|---|
| 200K | 809,719 | 827,521 | 839,884 |
| 50K  | 223,810 | **504,432** | 839,884 |

Large improvement, still not the asserted invariant. **Validated replacement: assert
overflow no longer DROPS TURNS** — `total_for_turns(24, 150K) > total_for_turns(12, 150K)
* 1.8`. Measured PRE-FIX 1.000 (extra turns discarded), POST-FIX 2.294. Red then green.
Making overflow cost MORE requires modelling compaction/restart, which no task does.

## N5 — Task A1's test threshold is mathematically impossible (CONFIRMED, both reviewers)

`_pool` draws `lognormal(8.0, 0.8)`; true p80/p50 = `exp(0.8 * 0.8416)` = **1.9607**.
Asserted `> 2.0`. Fix: sigma 0.9, or lower the bar to 1.9. Other 6 A1 tests pass.

## N6 — Task A1 rounds sub-1 volumes to ZERO tokens (CONFIRMED, new defect)

`np.rint(run_counts)`:

```
runs/day  runs/period   p50 uncached      p80   exp_runs
   0.024        0.480              0        0      0.480
   0.05         1.000          1,796    4,479      1.000
```

A node claims `expected_runs_per_period: 0.48` while reporting 0 tokens. Banker's rounding
also sends an exact 0.5 to zero. Low-frequency tasks are a normal Bid input.
**Fix: stochastic rounding** (floor + Bernoulli on the fractional part) so the expectation
is preserved.

## N7 — `fit_beta_scaled` cannot be registered in `FEATURE_FITTERS` (CONFIRMED, both)

`high` is required keyword-only; both call sites invoke `fitter(values, weights)` ->
`TypeError`. The plan never says how `high` reaches the fitter from the prior. Two
conflicting priors exist in-tree: `archetypes/*.yaml` use `high: 3.0`, `tests/conftest.py`
uses `high: 6.0`.

## N8 — Task B5 does not fix R16; the diagnosis was wrong (CONFIRMED)

40 stationary datasets:

```
uncorrected any-p<0.05 false-positive rate: 0.65
Benjamini-Hochberg false-positive rate    : 0.40      (nominal 0.05)
```

BH assumes uniform p-values under the null; per-feature `frac(p<0.05)` runs 0.10-0.33, so
it cannot rescue this. Controlled experiment isolating the true cause:

```
kstest vs CDF fitted from the comparison data : frac p<0.05 = 0.171  median p = 0.309
stats.ks_2samp                                : frac p<0.05 = 0.033  median p = 0.594
```

**The defect is the one-sample KS test against a CDF fitted from the same data
(anti-conservative). Fix: use `stats.ks_2samp` (recent vs older sample).** Power is fine
either way: 12/12 detection on a 2 sigma shift. B5's Step-1 test as written is flaky ~40%
of the time.

## N9 — A3's noise floor collapses to exactly 0 (CONFIRMED)

Once the retry Bernoulli and median jitter are fixed, an all-fixed run is fully
deterministic: `baseline_variance = 7.1242e+14, noise_floor = 0.0`. `above_noise_floor`
degenerates to `variance > 0` via exact float equality. It measures estimator determinism,
not Monte-Carlo error in the variance estimate — which is what R14 cared about. Proof it
misses the real case, ranks across 10 seeds:

```
tool_result_size  [5,5,5,5,5,5,6,5,6,6]
cache_hit_rate    [6,6,6,6,6,6,5,6,5,5]
```

Two factors trade ranks on seed noise; both marked `above_noise_floor: True`.
**Fix: measure the floor as spread across K all-fixed repetitions with different seeds.**

## N10 — R8's unpaired comparisons still not fixed

`simulate` still threads ONE continuing `rng` through baseline and all 12 factor runs;
only the new all-fixed run gets a fresh generator. Runs consume different numbers of draws
(a fixed factor consumes none; `aggregate_independent_runs` consumes a volume-dependent
count), so comparisons remain unpaired.

## N11 — B8 collides with A4 (CONFIRMED, both reviewers)

Plan v2 says B8 "shares no file with any chain". A4 modifies the same
`engine/archetype_loader.py` and `tests/test_archetype_loader.py`.

## N12 — D-D and D-E dropped; the Goal is unmet by any task

`grep` for D-D / D-E in plan v2 returns zero hits. The Goal claims "end-to-end against
real telemetry" but E1 generates a synthetic export and no task ingests real telemetry.

## N13 — R6's second half not closed

`turnCounters` is scoped per invocation of `normalizeAppInsightsRows`. A conversation
crossing the cron boundary restarts at `turn_index: 0`, producing duplicate
`(run_id, turn_index)` with DIFFERENT timestamps — so B7's dedupe key keeps both and
`turns_per_run` inflates. The two defects interact; neither task covers it.

## Execution-readiness findings

- **The worktree prohibition is FALSE.** `git worktree add` then
  `/home/.../cost-architect/.venv/bin/python -m pytest -q` -> **22 passed**. Absolute
  interpreter path plus pytest rootdir insertion works fine. And WITHOUT worktrees,
  parallel chains share one working tree and one git index, so each `git commit` snapshots
  another agent's half-written files and every `pytest` gate runs against them.
  **Fix: one worktree per chain, absolute venv path.**
- **The GATEWAY chain is blocked.** Plain vitest cannot load `worker/src/index.ts`:
  `Error: Only URLs with a scheme in: file, data, and node are supported by the default
  ESM loader. Received protocol 'cloudflare:'` (via `agents` -> `cloudflare:workers`).
  This kills D2, D3, D4. `runHarvest` also has no injectable seam — a naive test makes live
  calls to api.github.com and "passes" off a 401. **Fix: dependency injection for
  `runHarvest`, or `@cloudflare/vitest-pool-workers`.**
- **B6 breaks all 7 existing `run_refit` tests** (synthetic tags become unmapped) and makes
  the nightly Action exit non-zero on day one. Neither the workflow nor `main()` is in B6's
  file list.
- **B2 leaves the tree red until B4**, violating Constraints 10 and 11. B2 also breaks
  `test_claude_code_normalizes_to_standard_schema_and_maps_cache_fields` and
  `tests/fixtures/claude_code_sample.jsonl` still carries the phantom `thinking_tokens: 210`.
- **Constraint 11 mandates `npm test` for B2**, which edits the gateway before D1 creates
  that script.
- `requirements.txt` collides cross-chain (B3 ruamel.yaml / C1 jsonschema).
  `sync_model_profiles.py` declares no HTTP dependency.
- **C2's seed profile violates C2's own loader rule** (`context_window` ==
  `long_context_threshold` == 200000).
- **D2's `/api/harvest` is token-gated (401)** — undocumented, so a test "passes" off the
  pre-existing 401.
- **D4's `CREATE TABLE IF NOT EXISTS` is a no-op for an existing DO**; the widened INSERT
  then fails with `no such column: report_valid`. No migration anywhere in the plan.
- **Undefined references:** `_profiles()` (A4), `workload_graph_with_constant_days()` /
  `cache_sensitive_graph()` (A3, only partially specified), `CONDITIONAL_FEATURES` listed
  under B4 "Modify" but must be Created.
- **Paste-in defects:** B1's snippet omits its `return`; B2's snippet renames `outputs` ->
  `total_outputs` but leaves the surviving `outputs[:-1]` line -> `NameError`; B5's snippet
  sorts `(feature, p_value)` tuples then compares a tuple to a float -> `TypeError`.
- **E2 is unverifiable and in the wrong repo path**, and the golden fixture is the ENGINE
  envelope while `renderReport` expects the `CombinedReport` wrapper
  (`report.costArchitectResponse.rollup...`) — a shape mismatch E2 never mentions.
- **D3's "amber" UI instruction** touches `ui/styles.css`, in neither its file list nor its
  chain; `.gate-unknown` is currently grey.
- **D5 was silently dropped** (which GitHub credential the harvester commits with).
- **`tsc` still won't cover `test/**`** — a deliberate non-closure.
- **D-J partial:** `json.success` on an unparseable siteverify response throws uncaught out
  of the fetch handler.

## Verified GENUINELY CLOSED by plan v2 (do not re-litigate)

| Finding | Task | Evidence |
|---|---|---|
| F1 `fit_beta` crash | B1 | constant 0.5 -> a=b=500; all-zero -> a=1e-3,b=1000; dispersed -> fitted mean 0.2895 vs sample 0.2895 |
| F2 / R15 comments + knowledge | B3 | ruamel round-trip: comment lines **6 -> 6**, `routing_assumption` and curated `scope_tags` preserved |
| F3a / F3b tornado blind spots | A3 | `first_turn_input` ranks 4th on a real archetype; weight override moves cache variance 6.59e8 -> 8.96e9 |
| F5 dead `task_multiplier` | A4 | p50@10 / p50@1 = 16.06; suite stays green; correctly avoids v1's linearity trap |
| R9 environment | Constraints 1-5 | correct and complete |
| A1 `aggregate.py` itself | A1 | 6/7 tests pass; determinism holds; 22/22 existing pass; 1.44s at 10k trials |

## MISSED ENTIRELY by plan v2 (no task, not in the scope cut)

`tool_result_size`'s marginal at `t=1` absorbs `system_tokens + tools_tokens` when
`first_turn_input` is present: `input_1 - (input_0 + output_0) = sys + tools +
tool_result_1`. Turns >= 2 are clean. Bias on the fitted `tool_result_size` is
`(sys+tools)/(N-1)`.

## DESIGN CONSEQUENCE to surface (reviewer insight, not a defect)

After A1, per-run parameter spread averages away across N runs, so a realistic monthly
estimate reads `runs_per_day vs_base=0.32246`, `turns_per_run 0.00293`,
`output_per_turn 0.00011` — volume is ~100x everything else and the tornado permanently
answers "volume". Sum of `variance_vs_baseline` is 0.33, so two thirds of the range is
unattributed.

More important: **the archetype's EPISTEMIC uncertainty (how confident we are in the fit
itself) now averages away along with aleatory run-to-run noise.** The engine has no
representation of parameter-estimation uncertainty, so the monthly P80 the report leads
with is tight but OVERCONFIDENT — especially for a `seeded` archetype, where the
distribution is an educated guess rather than a fit. Nothing in v2 addresses this. It
should be modelled (draw archetype parameters once per trial, then sum N runs conditional
on that draw) or at minimum disclosed in the report.
