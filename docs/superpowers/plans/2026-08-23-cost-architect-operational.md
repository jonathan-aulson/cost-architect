# Cost Architect — Operational Readiness Implementation Plan (v3)

> **For agentic workers:** Implement task-by-task. Steps use checkbox (`- [ ]`) syntax.
> **v3 supersedes v1 and v2 entirely. There is no "plan v1" document — it was overwritten. Everything you need is in THIS file plus the spec.**

**Goal:** Make Cost Architect produce statistically correct estimates, and make its calibration loop capable of ingesting real telemetry without crashing, silently dropping data, or laundering a data gap into a calibrated fact.

**Spec:** `docs/superpowers/plans/2026-08-23-survey-findings.md`. **Read it first.** It holds the verified evidence for every defect (F1–F9, R1–R19, N1–N13) and every user decision (D-A…D-J).

**Honest goal boundary:** No task in this plan ingests real telemetry, because the App Insights credential does not exist yet. This plan makes the loop *correct and ready*; the user runs it against live data once credentials land. Do not claim otherwise in any commit message or doc.

---

## Global Constraints

1. **Python:** always `.venv/bin/python`. There is no `python` on PATH and system `python3` lacks pandas/scipy.
2. **Pip:** `.venv/bin/pip` is broken (stale shebang). Use `.venv/bin/python -m pip`.
3. **Worktrees are REQUIRED for parallel chains.** A worktree has no `.venv`, but the absolute path `/home/jonathan-aulson/projects/cost-architect/.venv/bin/python` works from inside one — verified, 22 passed. Without worktrees, parallel agents share one git index and each commit snapshots another agent's half-written files.
3a. Create yours with:
   ```bash
   git -C /home/jonathan-aulson/projects/cost-architect worktree add /tmp/ca-<CHAIN> -b chain/<CHAIN>
   ```
   Run every command with an explicit `cd /tmp/ca-<CHAIN>` and the absolute interpreter above.
4. **Never cite line numbers.** Locate code by symbol name.
5. **Absolute `cd` in every command.** Bash cwd resets between calls.
6. `engine/` stays pure — no network, no file I/O, no module-level mutable state. `engine/cli.py`, `engine/model_profiles.py`, `scripts/` are the I/O boundary.
7. **Determinism is cross-process, not just cross-call.** `simulate()` with a fixed seed must produce byte-identical JSON when run in two separate processes. Never key anything on `id()`, `hash()` of a str, or memory identity (see spec N1/N2).
8. **Never fabricate a telemetry value.** Unobservable ⇒ `null` or carried-forward. Never fit a degenerate constant and stamp it `calibrated`.
9. Token estimates only. Relative weights required; currency amounts forbidden in output.
10. Baseline is **22 passed**. Every task ends with the full suite green before its commit.
11. **No vacuous tests.** A test that asserts membership in a module constant, asserts only an echoed input, or passes on unmodified HEAD does not count. Every task's Step 2 must show the test genuinely failing first. Plan v2 shipped three vacuous tests; do not repeat that.

---

## Decisions (settled — do not re-litigate, do not ask)

| # | Decision |
|---|---|
| D-A | Volume = **sum of N iid runs**. |
| D-B | `output` = base, **excluding** reasoning; `reasoning` separate. Reasoning is unobservable for Anthropic sources ⇒ `reasoning_multiplier` is carried forward, never fitted to a degenerate constant. |
| D-C | Versioned in-repo **project→archetype map**. Unmapped projects reported loudly. |
| D-F | Model profiles derive from the **Azure AI Foundry catalog**. Build the sync script; commit a hand-seeded snapshot today. |
| D-G | Unknown profile fields get **family defaults + per-field provenance** (`published`/`inferred`/`seeded`). |
| D-I | Archetype mirror is **frozen**. |
| D-J | Turnstile stays fail-open but **loud**. |

**Deferred, with reason** (do not implement; the spec records why):
- **A2 overflow semantics** — the measured effect is ~2% on shipped archetypes, and making overflow cost *more* needs a compaction model nobody has specified.
- **A3 tornado** — after D-A the tornado permanently answers "volume" (vs_base 0.32 against 0.003 for everything else). Its value is near zero until it is redesigned as an elasticity analysis. Leave the existing tornado untouched.
- **Epistemic uncertainty** — after D-A the archetype's *fit* uncertainty averages away with run-to-run noise, so the monthly P80 is tight but overconfident. Real gap; needs design. Task C3 must **disclose** it in the report rather than model it.
- **E2 UI, E4 mirror** — polish.

---

## Execution chains

Each chain gets its own worktree and runs **strictly serially inside itself**. Chains run in parallel except where noted.

| Chain | Tasks | Worktree | Depends on |
|---|---|---|---|
| **REFIT** | B1 → B2 → B3 → B4 → B5 → B6 → B7 | `/tmp/ca-refit` | — |
| **ENGINE** | A1 → A4 → B8 | `/tmp/ca-engine` | — |
| **CONTRACT** | C1 → C2 → C3 | `/tmp/ca-contract` | — |
| **GATEWAY** | D1 → D2 → D3 → D4 | gateway repo, in place | — |
| **FINAL** | E1 → E3 | main worktree | all chains merged |

`requirements.txt` is touched by B3 (`ruamel.yaml`) and C1 (`jsonschema`). Both **append one line**; resolve the merge by keeping both.

**Merge order:** ENGINE → REFIT → CONTRACT → GATEWAY. After each merge run the full suite in the main worktree.

---

## Task A1 — Aggregate volume as a sum of independent runs

Spec R1. `_run_graph` scales one draw by the run count, so P80/P50 is 2.4408 at 1 run *and* at 480, where truth for 480 iid runs is 1.0469. Every multi-run P50 is ~1.56× low and every P80 badly high. The business spec leads with P80.

**Files:** create `engine/aggregate.py`, `tests/test_aggregate.py`; modify `engine/simulate.py::_run_graph`, `tests/test_simulate.py`.

**Interfaces produced:**
- `engine.aggregate.aggregate_independent_runs(per_run: Mapping[str, np.ndarray], run_counts: np.ndarray, rng: np.random.Generator, token_classes: Sequence[str]) -> dict[str, np.ndarray]`
- `engine.aggregate.EXACT_DRAW_BUDGET: int`
- `engine.aggregate.stochastic_round(values: np.ndarray, rng: np.random.Generator) -> np.ndarray`

- [ ] **Step 1: write `tests/test_aggregate.py`**

```python
"""Volume must aggregate as the SUM of N independent runs.

Scaling one draw by N leaves relative dispersion unchanged, which is the
opposite of what independent runs do: per-run variance averages out, so a
monthly total is far tighter than a single run.
"""

import numpy as np
import pytest

from engine.aggregate import EXACT_DRAW_BUDGET, aggregate_independent_runs, stochastic_round

CLASSES = ("a", "b")


def _pool(trials, rng):
    # sigma 0.9 -> per-run p80/p50 = exp(0.9 * 0.8416) = 2.13, comfortably
    # above the 2.0 bar asserted below. At sigma 0.8 it is 1.96 and the
    # assertion is mathematically unreachable (spec N5).
    return {
        "a": rng.lognormal(8.0, 0.9, size=trials),
        "b": rng.lognormal(6.0, 0.5, size=trials),
    }


def test_dispersion_shrinks_as_run_count_grows():
    trials = 4000
    pool = _pool(trials, np.random.default_rng(1))
    ratios = {}
    for n in (1, 10, 480):
        totals = aggregate_independent_runs(
            pool, np.full(trials, float(n)), np.random.default_rng(2), CLASSES
        )["a"]
        ratios[n] = float(np.percentile(totals, 80) / np.percentile(totals, 50))

    assert ratios[1] > 2.0, f"a single run keeps the full spread, got {ratios[1]}"
    assert ratios[10] < ratios[1]
    assert ratios[480] < 1.15, f"480 runs must concentrate, got {ratios[480]}"


def test_matches_brute_force_summation():
    trials, n = 2000, 50
    pool = _pool(trials * n, np.random.default_rng(3))
    brute = pool["a"].reshape(trials, n).sum(axis=1)

    small_pool = {k: v[:trials] for k, v in pool.items()}
    agg = aggregate_independent_runs(
        small_pool, np.full(trials, float(n)), np.random.default_rng(4), CLASSES
    )["a"]

    assert np.percentile(agg, 50) == pytest.approx(np.percentile(brute, 50), rel=0.05)
    assert np.percentile(agg, 95) == pytest.approx(np.percentile(brute, 95), rel=0.10)


def test_mean_scales_linearly_even_though_percentiles_do_not():
    trials = 4000
    pool = _pool(trials, np.random.default_rng(5))
    totals = aggregate_independent_runs(
        pool, np.full(trials, 100.0), np.random.default_rng(6), CLASSES
    )["a"]
    assert totals.mean() == pytest.approx(pool["a"].mean() * 100, rel=0.05)


def test_within_run_correlation_is_preserved():
    """Token classes come from the same run, so they must be summed with the
    SAME resampled indices."""
    trials = 3000
    base = np.random.default_rng(7).lognormal(8.0, 0.9, size=trials)
    pool = {"a": base, "b": base * 2.0}

    out = aggregate_independent_runs(pool, np.full(trials, 20.0), np.random.default_rng(8), CLASSES)

    assert np.allclose(out["b"], out["a"] * 2.0)


def test_zero_run_count_yields_zero():
    trials = 100
    pool = _pool(trials, np.random.default_rng(9))
    out = aggregate_independent_runs(pool, np.zeros(trials), np.random.default_rng(10), CLASSES)
    assert np.all(out["a"] == 0.0)


def test_sub_one_run_counts_preserve_their_expectation():
    """A task at 0.48 runs per period must not report zero tokens. Rounding to
    nearest sends every sub-0.5 count to zero, so a node would claim
    expected_runs_per_period=0.48 while reporting nothing (spec N6)."""
    trials = 40000
    pool = _pool(trials, np.random.default_rng(11))
    out = aggregate_independent_runs(
        pool, np.full(trials, 0.48), np.random.default_rng(12), CLASSES
    )["a"]

    nonzero_fraction = float((out > 0).mean())
    assert 0.44 < nonzero_fraction < 0.52, f"expected ~48% of trials to run, got {nonzero_fraction}"
    assert out.mean() == pytest.approx(pool["a"].mean() * 0.48, rel=0.05)


def test_stochastic_round_is_unbiased():
    rng = np.random.default_rng(13)
    for target in (0.48, 0.5, 1.4, 7.6):
        counts = stochastic_round(np.full(200000, target), rng)
        assert counts.mean() == pytest.approx(target, rel=0.02)
        assert counts.dtype == np.int64
        assert np.all(counts >= 0)


def test_negative_counts_clamp_to_zero():
    rng = np.random.default_rng(14)
    assert np.all(stochastic_round(np.full(1000, -3.0), rng) == 0)


def test_large_counts_use_the_approximation_and_stay_accurate():
    trials = 2000
    pool = _pool(trials, np.random.default_rng(15))
    n = 480.0

    exact = aggregate_independent_runs(pool, np.full(trials, n), np.random.default_rng(16), CLASSES)["a"]

    import engine.aggregate as agg_mod
    original = agg_mod.EXACT_DRAW_BUDGET
    try:
        agg_mod.EXACT_DRAW_BUDGET = 1
        approx = aggregate_independent_runs(
            pool, np.full(trials, n), np.random.default_rng(17), CLASSES
        )["a"]
    finally:
        agg_mod.EXACT_DRAW_BUDGET = original

    for q in (50, 80, 95):
        assert np.percentile(approx, q) == pytest.approx(np.percentile(exact, q), rel=0.03)
```

- [ ] **Step 2: confirm failure**

`cd /tmp/ca-engine && /home/jonathan-aulson/projects/cost-architect/.venv/bin/python -m pytest tests/test_aggregate.py -q`
Expected: `ModuleNotFoundError: No module named 'engine.aggregate'`.

- [ ] **Step 3: create `engine/aggregate.py`**

```python
"""Aggregate per-run simulation outcomes into per-period totals.

A period total is the SUM of N independent runs, not one run scaled by N. The
distinction is the difference between a monthly P80 that is ~2.4x the P50 and
one that is ~1.05x it: per-run variance averages out across many runs, so
period-level uncertainty is far smaller than run-level uncertainty. Scaling a
single draw preserves relative dispersion at every volume, which is simply the
wrong distribution.

Two strategies, chosen by cost:

* **Exact** -- resample per-run outcomes with replacement and sum. The SAME
  resampled indices are used for every token class, preserving the correlation
  between input and output within a run. Used while the draw count fits in
  EXACT_DRAW_BUDGET.
* **Moment-matched Gamma** -- for very large run counts, match the sum's mean
  and variance (both exactly linear in N) to a Gamma, which stays positive and
  right-skewed and converges to the normal limit. Within-run correlation is not
  preserved, which is acceptable because at these counts every class has already
  concentrated tightly around its mean.

CAVEAT worth knowing (spec, "design consequence"): this averages away the
archetype's parameter spread along with genuine run-to-run noise. That is
correct for aleatory variation, but the engine has no representation of
parameter-ESTIMATION uncertainty, so a period P80 is tighter than our real
confidence justifies -- especially for a `seeded` archetype. engine/report.py
discloses this; modelling it properly is future work.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

# Max per-run draws to materialize on the exact path. 2e7 float64 is ~160 MB
# before reduction.
EXACT_DRAW_BUDGET = 20_000_000


def stochastic_round(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Round to integers while preserving the expectation.

    Rounding to nearest would send every count below 0.5 to zero, so a task at
    0.48 runs per period would report zero tokens while its node still claimed
    expected_runs_per_period = 0.48. Low-frequency tasks (a few runs a month)
    are an ordinary bid input, so the count is floored and the fractional part
    becomes a Bernoulli: E[round(0.48)] == 0.48.
    """
    values = np.maximum(np.asarray(values, dtype=float), 0.0)
    floor = np.floor(values)
    return (floor + (rng.random(values.shape) < (values - floor))).astype(np.int64)


def aggregate_independent_runs(
    per_run: Mapping[str, np.ndarray],
    run_counts: np.ndarray,
    rng: np.random.Generator,
    token_classes: Sequence[str],
) -> dict[str, np.ndarray]:
    """Sum ``run_counts[i]`` independent per-run outcomes for each trial ``i``.

    ``per_run`` maps a token class to iid single-run outcomes; every array must
    share one length, which is also the trial count.
    """
    counts = stochastic_round(run_counts, rng)
    trials = counts.shape[0]
    totals = {cls: np.zeros(trials, dtype=float) for cls in token_classes}

    total_draws = int(counts.sum())
    if total_draws == 0:
        return totals

    pool_size = len(next(iter(per_run.values())))

    if total_draws <= EXACT_DRAW_BUDGET:
        indices = rng.integers(0, pool_size, size=total_draws)
        starts = np.zeros(trials, dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        nonzero = counts > 0
        # reduceat needs strictly increasing segment starts; filtering to
        # non-empty trials guarantees that (a zero-count trial repeats the
        # previous offset and reduceat would return an element, not a sum).
        segment_starts = starts[nonzero]
        for cls in token_classes:
            gathered = np.asarray(per_run[cls], dtype=float)[indices]
            totals[cls][nonzero] = np.add.reduceat(gathered, segment_starts)
        return totals

    for cls in token_classes:
        samples = np.asarray(per_run[cls], dtype=float)
        total_mean = counts * float(samples.mean())
        total_var = counts * float(samples.var())
        usable = (total_mean > 0) & (total_var > 0)
        # Gamma(shape=mean^2/var, scale=var/mean) matches both moments exactly.
        shape = np.where(usable, total_mean**2 / np.where(total_var > 0, total_var, 1.0), 1.0)
        scale = np.where(usable, total_var / np.where(total_mean > 0, total_mean, 1.0), 0.0)
        totals[cls] = np.where(usable, rng.gamma(shape, scale), total_mean)

    return totals
```

- [ ] **Step 4: wire into `engine/simulate.py`**

Add beside the existing `build_sampler` import shim:

```python
try:  # pragma: no cover - import shim for running as a standalone script
    from .aggregate import aggregate_independent_runs
except ImportError:  # pragma: no cover
    from aggregate import aggregate_independent_runs
```

In `_run_graph`, replace `task_totals = {cls: run_result[cls] * task_mult for cls in TOKEN_CLASSES}` with:

```python
                # A period total is the SUM of task_mult independent runs, not
                # one run scaled by task_mult -- see engine/aggregate.py.
                task_totals = aggregate_independent_runs(
                    run_result, task_mult, rng, TOKEN_CLASSES
                )
```

- [ ] **Step 5: add the engine-level regression test to `tests/test_simulate.py`**

```python
def test_period_totals_concentrate_as_volume_grows(archetypes, model_profiles):
    """Engine-level guarantee: a month of runs is far tighter, relatively, than
    a single run. The old scaling gave a constant P80/P50 at every volume."""
    def graph(runs_per_day):
        return {"org_id": "o", "teams": [{"team_id": "t", "projects": [{"project_id": "p",
            "tasks": [{
                "task_id": "t",
                "presumed_model": "gpt-4o",
                "system_tokens": 500,
                "tools_tokens": 200,
                "tool_result_size": "tool_result_size",
                "turns_per_run": "turns_per_run",
                "cache_hit_rate": "cache_hit_rate",
                "output_per_turn": "output_per_turn",
                "retry_rate": "retry_rate",
                "volume": {"runs_per_day": runs_per_day, "working_days": 20},
            }]}]}]}

    def ratio(runs_per_day):
        result = simulate(graph(runs_per_day), archetypes, model_profiles, trials=1500, seed=11)
        p = result["rollup"]["by_model"]["gpt-4o"]["percentiles"]["input_uncached"]
        return p["p80"] / p["p50"]

    assert ratio(0.05) > ratio(24)
    assert ratio(24) < 1.3


def test_simulate_is_deterministic_across_processes(tmp_path, archetypes, model_profiles):
    """Constraint 7. The in-process determinism test cannot catch a seed derived
    from id() or a randomized hash() -- those are stable within one process and
    differ between processes (spec N1)."""
    import json, subprocess, sys, textwrap
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from engine.simulate import simulate
        payload = json.load(open({str(tmp_path / "in.json")!r}))
        print(json.dumps(simulate(payload["g"], payload["a"], payload["m"],
                                  trials=300, seed=7), sort_keys=True))
    """), encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps({
        "g": _single_task_graph_for_determinism(), "a": archetypes, "m": model_profiles
    }), encoding="utf-8")

    runs = [
        subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True).stdout
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
```

Add `REPO_ROOT = Path(__file__).resolve().parents[1]` and a module-level `_single_task_graph_for_determinism()` returning the same single-task graph shape used above with literal (non-archetype-reference) specs.

- [ ] **Step 6:** `cd /tmp/ca-engine && /home/jonathan-aulson/projects/cost-architect/.venv/bin/python -m pytest -q` — all green.

- [ ] **Step 7: commit** `fix(engine): aggregate volume as a sum of independent runs`

---

## Task A4 — Emit a volume block the engine reads

Spec F5. `build_task_from_archetype` emits `task_multiplier`, which `simulate()` never reads.

**Files:** modify `engine/archetype_loader.py`, `tests/test_archetype_loader.py`.

**Interface:** `build_task_from_archetype(path, task_id, presumed_model, *, system_tokens=0, tools_tokens=0, volume: Mapping | None = None)`. `task_multiplier` is **removed**.

- [ ] **Step 1:** Add to `tests/test_archetype_loader.py` (defining the missing helpers the plan previously assumed):

```python
from pathlib import Path
import pytest
from engine.archetype_loader import build_task_from_archetype
from engine.simulate import simulate

REPO_ROOT = Path(__file__).resolve().parents[1]


def _profiles():
    return {"m": {
        "context_window": 1_000_000,
        "long_context_threshold": 200_000,
        "reasoning_configured": True,
        "cache_write_ratio": 0.25,
    }}


def _graph(task):
    return {"org_id": "o", "teams": [{"team_id": "t",
            "projects": [{"project_id": "p", "tasks": [task]}]}]}


def test_built_task_has_no_field_the_engine_ignores():
    task = build_task_from_archetype(
        REPO_ROOT / "archetypes/agentic_coding_medium_repo.yaml", "t1", "m")
    assert "task_multiplier" not in task


def test_volume_reaches_the_engine():
    """Assert MEAN scaling, not percentile linearity -- after A1 a period total
    is a sum of independent runs, so its mean scales linearly but its
    percentiles do not."""
    def p50_for(runs_per_day):
        task = build_task_from_archetype(
            REPO_ROOT / "archetypes/agentic_coding_medium_repo.yaml", "t1", "m",
            volume={"runs_per_day": runs_per_day, "working_days": 1, "active_users": 1})
        result = simulate(_graph(task), {}, _profiles(), trials=800, seed=3)
        return result["rollup"]["by_model"]["m"]["percentiles"]["input_uncached"]["p50"]

    assert p50_for(10) > p50_for(1) * 5
```

- [ ] **Steps 2-5:** confirm failure, implement (emit `volume` when given, drop `task_multiplier`, keep the docstring explaining why the old field was dead), suite green, commit.

---

## Task B8 — Let the engine load a carried-forward archetype key

Spec R10/N11. B3 carries forward `fitted` keys with no fitter; `load_archetype_task_fields` raises on exactly those. **B8 runs in the ENGINE chain after A4** because it shares both files with A4 — plan v2 wrongly called it independent.

**Interface:** `load_archetype_task_fields(path, *, strict: bool = False)`. Unknown fields are skipped with `warnings.warn`; `strict=True` raises as before.

- [ ] Steps: failing test (an archetype with an unknown `fitted` key loads, the key is absent from the result, a warning fires; `strict=True` still raises) → confirm → implement → suite green → commit.

---

## Task B1 — Stop `fit_beta` crashing on a constant rate

Spec F1. Verified by a reviewer: the clamp gives constant-0.5 → `a=b=500`, all-zero → `a=1e-3, b=1000`, dispersed → fitted mean 0.2895 vs sample 0.2895.

**Files:** modify `refit/refit.py::fit_beta`, `tests/test_refit.py`.

- [ ] **Step 1:** failing tests — constant `0.5`; all-zero; a dispersed `rng.beta(2,5,size=5000)` sample whose fitted mean must be within `rel=0.05` of `2/7`. Assert `math.isfinite`, `a>0`, `b>0`, `a+b <= MAX_BETA_CONCENTRATION + 1e-6`.

- [ ] **Step 2:** confirm `ZeroDivisionError`.

- [ ] **Step 3:** add `MAX_BETA_CONCENTRATION = 1000.0` near the other constants with a comment that concentration explodes as variance → 0, then replace the tail of `fit_beta` — **note the `return`, which plan v2's snippet omitted (spec N19):**

```python
    max_variance = mean * (1 - mean)
    if variance >= max_variance:
        variance = max_variance * 0.5
    if variance <= 0:
        concentration = MAX_BETA_CONCENTRATION
    else:
        concentration = min(max_variance / variance - 1.0, MAX_BETA_CONCENTRATION)
    concentration = max(concentration, 1e-3)
    a = max(mean * concentration, 1e-3)
    b = max((1 - mean) * concentration, 1e-3)
    return {"dist": "beta", "a": float(a), "b": float(b)}
```

- [ ] **Steps 4-5:** suite green, commit.

---

## Task B2 — One reasoning-token convention (D-B)

Spec R2/R18/N3. Four sites disagree. `harvest.md` says `output` includes reasoning; `normalize_copilot_cli` subtracts it out; `normalize_claude_code` reads `usage.thinking_tokens`, **a field the Anthropic API does not emit**; the gateway does neither. Per **D-B**, `output` is the base.

**Critical correction to plan v2 (spec N3):** excluding a zero-base turn from the *multiplier* while still averaging its zero into `output_per_turn` makes the understatement **worse** (10.5× vs 8.4×). Exclude such turns from **both** statistics.

**Files:** `telemetry/harvest.md`, `telemetry/normalize.py`, `tests/fixtures/claude_code_sample.jsonl`, `refit/refit.py::derive_run_features`, `tests/test_normalize.py`, `tests/test_refit.py`.

**Do NOT edit the gateway here.** Cross-repo edits from a Python chain break Constraint 11 (there is no `npm test` yet). The matching `normalize.ts` change is **Task D1**.

**Interface:** `fit_beta_scaled(values, weights, low: float, high: float) -> dict` — **positional, not keyword-only**, because `FEATURE_FITTERS` dispatches as `fitter(values, weights)` (spec N7). It is therefore **not** registered in `FEATURE_FITTERS`; `refit_archetype` calls it explicitly, taking `low`/`high` from the existing prior (falling back to `low=1.0, high=3.0`, matching `archetypes/*.yaml`).

- [ ] **Step 1: failing tests**

Cover, with literal numbers:
- `normalize_claude_code` sets `reasoning` to `None` (Anthropic does not expose a separable thinking count) and `output` to `output_tokens`.
- Update `tests/fixtures/claude_code_sample.jsonl` to drop the phantom `thinking_tokens`, and update `test_claude_code_normalizes_to_standard_schema_and_maps_cache_fields`, which currently asserts `reasoning == 210`.
- `normalize_copilot_cli` keeps `output = completion_tokens - reasoning_tokens`.
- `derive_run_features`: `output_per_turn` from base output only; `reasoning_multiplier` = mean of `(output+reasoning)/output` over turns **with base output > 0**, and `1.0` when no reasoning.
- **The N3 case:** two turns, base `100`/`0` with reasoning `0`/`950`. Excluding the zero-base turn from *both* statistics gives `output_per_turn = 100` and multiplier `1.0`; reconstruction `100` against a true *billable-turn* output of `100`. Assert reconstruction is within 10% of the mean over **billable** turns, and assert the run records `zero_output_turns == 1` so the information is not silently lost.
- `tool_result_size` marginal still uses **total** output.
- `fit_beta_scaled` recovers a known band with `low=1.0, high=3.0`, and survives a constant input.

- [ ] **Step 2:** confirm failures.

- [ ] **Step 3: implement.** In `derive_run_features` — **note `total_outputs` is used in the marginal line; plan v2's snippet left a stale `outputs` reference (spec N19):**

```python
        inputs = originals["total_input"].to_numpy(dtype=float)
        # What enters the next turn's context (the engine folds base+reasoning
        # into accumulated_history), so the marginal below must use it.
        total_outputs = originals["total_output"].to_numpy(dtype=float)
        # EXCLUDES reasoning: the engine treats output_per_turn as the
        # pre-reasoning base and multiplies by reasoning_multiplier.
        base_outputs = originals["output"].to_numpy(dtype=float)

        # A turn that emitted only reasoning has no base output and an
        # undefined ratio. It must be excluded from BOTH statistics: dropping
        # it from the multiplier alone while still averaging its zero into
        # output_per_turn makes the reconstruction worse, not better.
        billable = base_outputs > 0
        zero_output_turns = int((~billable).sum())
        if billable.any():
            output_per_turn = float(np.mean(base_outputs[billable]))
            ratios = total_outputs[billable] / base_outputs[billable]
            reasoning_multiplier = float(np.mean(np.maximum(ratios, 1.0)))
        else:
            output_per_turn = 0.0
            reasoning_multiplier = 1.0

        if turns_per_run >= 2:
            marginal = np.maximum(inputs[1:] - (inputs[:-1] + total_outputs[:-1]), 0.0)
            tool_result_size = float(np.mean(marginal))
        else:
            tool_result_size = first_turn_input
```

Add `reasoning_multiplier` and `zero_output_turns` to the appended row dict and to **both** empty-frame column lists. Add `fit_beta_scaled` (positional `low`/`high`, delegating to `fit_beta` for the concentration clamp, with a docstring explaining why `high` comes from the prior rather than the sample maximum — spec R17). Teach `_distribution_cdf` about `beta_scaled`. Update `harvest.md`'s `output`/`reasoning` rows. Set `row["reasoning"] = None` in `normalize_claude_code` with the explanatory comment.

- [ ] **Steps 4-5:** suite green, commit. **The commit message must note that the matching gateway change is Task D1.**

---

## Task B3 — Merge into archetypes, preserving comments

Spec F2/R15. Verified: `ruamel.yaml` round-trip keeps comment lines 6 → 6 and preserves `routing_assumption`, curated `scope_tags`, and unfitted keys.

**Files:** `refit/refit.py`, `requirements.txt`, `tests/test_refit.py`.
Install: `/home/jonathan-aulson/projects/cost-architect/.venv/bin/python -m pip install ruamel.yaml`.

**Interfaces:** `_load_existing_doc(archetypes_dir, archetype) -> dict | None`; `PRESERVED_KEYS`; records gain `observed_models` and `carried_forward`; the writer uses `ruamel.yaml.YAML()` round-trip and **mutates the loaded document in place**.

- [ ] Steps: failing tests (including a **comment-count assertion**: the shipped `agentic_coding_medium_repo.yaml` has 6 `#` lines and must still have 6 after a calibration cycle) → confirm → implement → suite green → commit.

---

## Task B4 — Never fit an unobservable feature

Spec R13. `retry_rate` is identically 0 when the source cannot mark retries; `reasoning_multiplier` is identically 1.0 when it cannot break out thinking. Fitting either produces a degenerate distribution whose CDF at the only observed value is 0, so the KS test returns `D=1.0, p=0.0` and **drift is flagged unconditionally** — which breaks the existing `test_stable_archetype_has_no_drift`.

**Interfaces:** **CREATE** `CONDITIONAL_FEATURES = frozenset({"retry_rate", "reasoning_multiplier"})` (plan v2 wrongly listed this as a modification); `_feature_is_observable(feature, run_features) -> bool`; `_check_drift(run_features, carried_forward: frozenset[str], now)`.

Observability rule: a conditional feature carries signal only if some value differs from its degenerate default — `> 0` for `retry_rate`, `> 1.0` for `reasoning_multiplier`.

- [ ] Steps: failing tests (each feature carried forward when flat, fitted when it varies; `test_stable_archetype_has_no_drift` still passes) → confirm → implement → suite green → commit.

---

## Task B5 — Fix the drift test's false-positive rate

Spec N8. Plan v2's Benjamini–Hochberg fix **does not work**: measured false-positive rate 0.40 against a nominal 0.05, because the p-values are not uniform under the null. The real defect is running a **one-sample KS test against a CDF fitted from the comparison data**, which is anti-conservative.

Independently re-validated:

```
one-sample vs fitted CDF : frac p<0.05 = 0.150   (nominal 0.05)
ks_2samp                 : frac p<0.05 = 0.043
ks_2samp power on 2-sigma shift: 100%
```

**Fix: replace the one-sample KS with `stats.ks_2samp(recent_sample, older_sample)`.** No distribution fitting, no CDF, no multiplicity correction needed. `_distribution_cdf` becomes unused by `_check_drift` — leave the function (B2 still needs it nowhere else; delete it only if nothing references it).

**Interfaces:** `DRIFT_MIN_SAMPLE_PER_SIDE = 20`, superseding `MIN_DRIFT_SAMPLE` for this check; document the precedence in a comment.

- [ ] **Step 1: failing tests**
  - **Calibration:** 40 datasets drawn from one stationary process; assert the flag rate is `< 0.15`. A single-dataset `assert drift is False` is flaky by construction — do not write one.
  - **Power:** a recent window shifted by 2σ must flag, across ≥ 10 seeds, ≥ 90% of the time.
  - Both sides below `DRIFT_MIN_SAMPLE_PER_SIDE` ⇒ `False`.
- [ ] **Steps 2-5:** confirm, implement, suite green, commit.

---

## Task B6 — Map project tags to archetypes (D-C)

Spec R3. Real telemetry's `archetype` column holds **project** names from `[TRACE_META] project=`, so refit would write `archetypes/billing.yaml` and never calibrate a shipped archetype; untagged rows are silently dropped and the nightly Action reports `changed=false`.

**Files:** create `archetype_map.yaml`; modify `refit/refit.py` (`run_refit`, `main`), `.github/workflows/nightly-refit.yml`, `tests/test_refit.py`.

**Interfaces:**
- `load_archetype_map(path) -> dict[str, str]`
- `run_refit(..., archetype_map_path="archetype_map.yaml")` returns `{"records": {...}, "unmapped": {tag: run_count}, "untagged_runs": int}` — **a return-shape change.**

**Two hazards plan v2 missed (spec):**
1. **All 7 existing `run_refit` tests use synthetic tags** (`busy_archetype`, `stable_archetype`, …). They must be updated — either give them an identity mapping via the new `archetype_map_path` parameter, or seed a test map fixture. Update every one.
2. **`main()` must NOT exit non-zero merely because something is unmapped**, or `nightly-refit.yml` fails on day one. Print a clear warning listing unmapped tags and untagged run counts, and exit non-zero **only** when there were runs in the window and zero records were written.

Identity-mapping rule: a tag that already names an existing archetype file maps to itself, so an explicit map entry is only needed for genuine project tags.

- [ ] Steps: failing tests (mapped tag → mapped file; unmapped tag → reported, no file; untagged counted; `main()` warns but exits 0 when some records were written; exits non-zero when none were) → confirm → implement → **update the 7 existing tests** → suite green → commit.

---

## Task B7 — Bound telemetry growth and make ingestion idempotent

Spec F6 + duplicate-ingestion risk. The harvester commits one CSV per source per night forever; `load_telemetry` reads them all; and a re-run or overlapping window duplicates rows, inflating `turns_per_run`.

**Interface:** `load_telemetry(telemetry_dir, now=None)` skips files whose filename date (`%Y%m%d` or `%Y-%m-%d`) is older than `RECENCY_WINDOW_DAYS + 2` days, and de-duplicates on `(run_id, turn_index, retry_of, timestamp)` keeping the first occurrence.

**Known limitation to record in the docstring (spec N13):** the gateway's `turnCounters` is scoped per harvest batch, so a conversation crossing the cron boundary restarts at `turn_index: 0` and produces duplicate `(run_id, turn_index)` pairs with *different* timestamps, which this key keeps. Fixing that belongs in the gateway.

- [ ] Steps: failing tests (out-of-window file skipped; undated filename still read; **the same CSV present twice yields identical run features**) → confirm → implement → suite green → commit.

---

## Task C1 — The estimate report contract

**Files:** create `schemas/estimate_report.schema.json`, `tests/test_report_schema.py`; modify `requirements.txt`.
Install: `.venv/bin/python -m pip install jsonschema` (already present, but declare it).

**This is the full specification — there is no prior document to diff against.** JSON Schema draft 2020-12, `"additionalProperties": false` at every level.

Required top level: `schema_version` (semver string), `generated_at` (string), `trials` (int ≥ 1), `seed` (int), `token_weights`, `assumptions`, `provenance`, `model_profiles`, `rollup`, `tornado`, `limitations`. Optional: `estimate_id`, `nodes`, `per_run`.

- `token_weights`: object requiring exactly the five token classes, each a number ≥ 0.
- `assumptions`: array of `{name: string, value: any, source: "user"|"default"|"archetype"|"model_profile", note?: string}`.
- `provenance`: `{seeded_share: number 0-1, calibrated_share: number 0-1, archetypes: [{archetype: string, provenance: "seeded"|"calibrated", sample_size: int ≥ 0, drift?: bool, carried_forward?: [string], weighted_share?: number 0-1}]}`.
- `model_profiles`: object mapping model id → `{family: string, provenance: "published"|"inferred"|"seeded"}`.
- `rollup` and each `nodes` value use `$defs/node`: `{node_type: "org"|"team"|"project"|"task", node_id: string, by_model: {<model>: {percentiles: {<all five classes>: {p50,p80,p95 numbers ≥ 0}}, event_rates: {overflow, threshold_crossed numbers 0-1}, expected_runs_per_period: number ≥ 0}}}`.
- `per_run`: same `$defs/node` shape, carrying single-run percentiles.
- `tornado`: array of `{assumption: string, variance: number ≥ 0, variance_share: number}` — **matching the engine's CURRENT output**, since A3 is deferred and the tornado is untouched.
- `limitations`: array of strings. Required so the report can carry the epistemic-uncertainty disclosure.

- [ ] Steps: failing tests (a minimal valid report; missing `rollup` rejected; an added `estimated_cost_usd` rejected — the no-currency invariant; a missing token class rejected; a missing `limitations` rejected) → confirm → write schema → suite green → commit.

---

## Task C2 — Model Profile data product (D-F, D-G)

**Files:** create `engine/model_profiles.py`, `scripts/sync_model_profiles.py`, `model_profiles/_families.yaml`, `model_profiles/*.yaml`, `tests/test_model_profiles.py`.

**Interfaces:** `load_model_profiles(directory) -> dict[str, dict]`; `REQUIRED_PROFILE_FIELDS`; `FIELD_PROVENANCE_VALUES = frozenset({"published","inferred","seeded"})`; `scripts/sync_model_profiles.py --catalog-json PATH --output DIR` (reads a saved catalog file — **no network, no HTTP dependency**; the user has no Foundry credential today, so the script is exercised against a recorded fixture).

Profile fields: `model_id`, `display_name`, `family`, `source`, `last_reviewed`, `context_window`, `long_context_threshold`, `reasoning_configured`, `cache_write_ratio`, `token_weights`, `field_provenance`.

**Loader must reject:** a `model_id` disagreeing with the filename; a missing required field; `token_weights` whose keys are not exactly the five token classes; a `field_provenance` value outside the enum; and **`long_context_threshold >= context_window`** (otherwise the threshold event is redundant with overflow).

**Seed set** — every model id referenced anywhere in the repos must exist, or something that works today breaks:
- `claude-sonnet-4` — named by all four archetypes' `scope_tags` and by `engine/sample_input.json`
- `claude-opus-4` — the business spec's Figure 7
- plus the current Claude family.

**Spec N15:** a seeded profile must satisfy the loader's own rule. Use `context_window: 200000` with `long_context_threshold: 150000`, matching `tests/conftest.py`.

`_families.yaml` maps family → default `cache_write_ratio`, `token_weights`, `reasoning_configured`, and the provenance to stamp when a value comes from the family rather than the model.

- [ ] Steps: failing tests (every shipped profile loads and is complete; `field_provenance` covers every required field with a valid value; each rejection rule fires; a loaded profile drives a simulation; the sync script maps a recorded catalog fixture onto family defaults) → confirm → implement → suite green → commit.

---

## Task C3 — Report envelope and CLI

**Files:** create `engine/report.py`, `engine/cli.py`, `tests/test_cli.py`.

**Interfaces:**
- `engine.report.SCHEMA_VERSION = "1.0.0"`
- `build_report(simulation, archetype_docs, model_profiles, assumptions, *, estimate_id=None, generated_at, schema_version=SCHEMA_VERSION) -> dict`
- `engine.cli.main(argv=None) -> int`
- CLI: `--task PATH=MODEL_ID` (repeatable), `--model-profiles DIR`, `--org-id`, `--runs-per-day`, `--active-users`, `--working-days`, `--system-tokens`, `--tools-tokens`, `--trials`, `--seed`, `--estimate-id`, `--generated-at`, `--out`

**Required behaviours:**
- **Unique task ids:** `f"{path.stem}@{model_id}"`. `path.stem` alone collides when two models share one archetype — the business spec's own Bid example — silently dropping a model (spec R10).
- `build_report` emits `model_profiles` provenance, the `per_run` node, and `limitations`, which **must** include this string verbatim:
  `"Period-level percentiles reflect run-to-run variation only. The engine does not model uncertainty in the fitted archetype parameters themselves, so a period P80 is tighter than our confidence justifies -- most of all for a seeded archetype."`
- `seeded_share` is weighted by each archetype's cost-weighted P50 contribution, not by archetype count.
- Unknown model ⇒ exit 2, naming the known models.

- [ ] Steps: failing tests (schema-valid report; `seeded_share == 1.0` for the shipped seeded archetypes; presumed model recorded as an assumption; deterministic; unknown model exits 2; malformed `--task` exits 2; **two tasks on one archetype with different models yield two nodes and both models in the rollup**; `limitations` contains the disclosure) → confirm → implement → suite green → commit.

---

## Task D1 — Gateway tests + the `normalize.ts` fixes

**Files (gateway repo, in place):** create `worker/vitest.config.ts`, `worker/test/normalize.test.ts`, `worker/test/a2a.test.ts`; modify `worker/package.json`, `worker/src/normalize.ts`.

**Do not modify `worker/tsconfig.json`.** Its `include` is `src/**/*.ts`, which is why `npx tsc --noEmit` passes today; widening it would need vitest types and break the gate.

Setup: add `"test": "vitest run"` and `"vitest": "^3.2.4"`, then `cd /home/jonathan-aulson/projects/cost-architect-gateway/worker && npm install`.

**Only `normalize.ts` and `a2a.ts` are importable under plain vitest.** `index.ts`/`estimate-session.ts` pull in `cloudflare:workers` via the Agents SDK and die on the ESM loader (spec). D2/D3 handle that with dependency injection.

Tests — normalize: the OTel cache back-out (`1000 - 600 - 100 = 300`); negative uncached clamps to 0; per-conversation `turn_index` in arrival order; `retry_of` and `tool_calls_count` always null; archetype from the `TRACE_META` `project=` tag only; `extractTraceMeta` on absent/unparseable/well-formed text; Copilot rows leave token columns null; `toCsv` header order and comma escaping.

Tests — a2a: agent-card base path is preserved; spec-shaped artifact parsed as JSON; flatter `message` shape; raw result when no text part; plain text when not JSON; card without `url` falls back to base.

**Two real bugs to fix in `normalize.ts` (these tests fail against current source):**
1. `run_id` collapses to `""` — KQL `tostring()` of an absent key returns `""`, not null, so the `??` chain never fires and every uncorrelated span joins one fake run. Treat empty string as absent.
2. Subtract reasoning out of the reported output, matching D-B and Task B2: `output` is the base.

- [ ] Steps: add runner → write tests → run → fix the two bugs → `npm test && npx tsc --noEmit` → commit.

---

## Task D2 — Make harvester failure detectable

Spec R5. `runHarvest` swallows both source errors and always resolves `{committed: []}`; `scheduled()` doesn't await it; `POST /api/harvest` returns 200 when both sources threw. Re-running also overwrites the same-day CSV via the existing sha, permanently losing the earlier window.

**Testability (spec):** `runHarvest` has no injectable seam and `index.ts` cannot be imported under plain vitest. **Refactor `runHarvest` to accept an optional dependency bundle** so it is testable without touching `index.ts`:

```typescript
export interface HarvestDeps {
  fetchCopilot: typeof fetchCopilotOrgMetrics;
  queryInsights: typeof queryAppInsights;
  commit: typeof commitFile;
}
export async function runHarvest(env: Env, deps: HarvestDeps = defaultDeps): Promise<HarvestResult>
```

**Interface:** `HarvestResult = {committed: string[]; errors: {source: string; message: string}[]; rowCounts: Record<string, number>}`.

`POST /api/harvest` returns **502** when any source errored, **409** when every source returned zero rows. **Note the route is already gated by `X-Harvest-Admin-Token` (401 without it)** — a test that forgets the header passes off the pre-existing 401.

Commit path gains a run-scoped suffix so a re-run cannot clobber an earlier window. `scheduled()` awaits the harvest inside `ctx.waitUntil` so a failure marks the cron invocation failed.

- [ ] Steps: failing tests with injected deps (a throwing source surfaces in `errors`; zero rows everywhere; a successful run reports `rowCounts`) → confirm → implement → `npm test && npx tsc --noEmit` → commit.

---

## Task D3 — Close the approval gate

Spec R4. Any truthy `approval_gate` that isn't the literal `"human_review_required"` maps to `"auto_approved"` — so a judge returning `"rejected"` renders the green banner. The wire format is unverified (open question I6), making vocabulary drift the *expected* case. Separately `a2a.ts` returns `json?.result ?? json`, passing a JSON-RPC **error envelope** (HTTP 200) through as an estimate.

**The `"unknown"` value and its type already exist** in `types.ts` and `estimate-session.ts` — only the truthy fallthrough is the bug. `ui/styles.css`'s `.gate-unknown` is currently **grey**; change it to amber in this task (it is in this task's file list).

- [ ] **Step 1: failing tests** — `"rejected"`, `"blocked"`, `"needs_revision"`, `true`, `{}` each resolve to something other than `"auto_approved"`; only the literal `"auto_approved"` approves; a `{jsonrpc, error}` response makes `sendA2AMessage` throw.

Gate logic is pure — extract it as `resolveApprovalGate(judgeResponse): "auto_approved"|"human_review_required"|"unknown"` in a new `worker/src/gate.ts` so it is testable without importing `estimate-session.ts`.

- [ ] **Steps 2-5:** confirm, implement (allow-list; JSON-RPC error throws before text extraction), `npm test && npx tsc --noEmit`, commit.

---

## Task D4 — Validate the persona response

**Files:** create `worker/src/schema.ts`, `worker/test/schema.test.ts`, `worker/test/fixtures/estimate_report.golden.json`; modify `worker/src/types.ts`, `worker/src/estimate-session.ts`.

**Runs after CONTRACT is merged** — the golden fixture needs `engine/cli.py` and `model_profiles/`.

Generate the fixture (the only cross-repo step; note the absolute paths and that `claude-sonnet-4` exists because C2 seeds it):

```bash
cd /home/jonathan-aulson/projects/cost-architect && .venv/bin/python -m engine.cli \
  --task archetypes/agentic_coding_medium_repo.yaml=claude-sonnet-4 \
  --model-profiles model_profiles \
  --runs-per-day 6 --active-users 4 --working-days 20 \
  --trials 200 --seed 42 --estimate-id golden \
  --generated-at 2026-08-23T00:00:00+00:00 \
  --out /home/jonathan-aulson/projects/cost-architect-gateway/worker/test/fixtures/estimate_report.golden.json
```

`validateEstimateReport(value): {valid: boolean; errors: string[]}`, mirroring C1 — **including rejecting unknown top-level keys**, or a persona response carrying `estimated_cost_usd` passes the one place the no-currency invariant can be enforced.

**Persistence (spec N17):** `CREATE TABLE IF NOT EXISTS` is a no-op for an existing DO, so widening the DDL alone makes the `INSERT` fail with `no such column`. Add an explicit migration in `onStart` — `ALTER TABLE transcript ADD COLUMN report_valid INTEGER` / `report_errors TEXT`, each wrapped so an already-applied migration is not an error — then widen the `INSERT`. Without persistence the reload path returns `reportValid === undefined` and the UI silently shows the generic empty state.

`resolveJsonModule` is **already set**; do not add it and do not stage `tsconfig.json`.

- [ ] Steps: generate fixture → failing tests (accepts the golden report; rejects a missing `rollup`; rejects a missing token class; rejects `estimated_cost_usd`; rejects a non-object; reports every problem not just the first; a reloaded transcript still carries the verdict) → implement → wire in with the migration → `npm test && npx tsc --noEmit` → commit.

---

## Task E1 — End-to-end proof

**Files:** create `tests/test_end_to_end.py`. Runs in the main worktree after all chains merge.

Must exercise **real production shapes**, not shapes chosen to pass:
- Tagged with a **project name** that `archetype_map.yaml` maps onto an archetype — never the archetype name directly.
- `retry_of` always null ⇒ `retry_rate` in `carried_forward`.
- `reasoning` null for the Claude source ⇒ `reasoning_multiplier` **also** in `carried_forward`, seeded prior intact.
- Drawn from **one stationary process** ⇒ assert `drift is False`. With `ks_2samp` (B5) the false-positive rate is 0.043, so a single-dataset assertion is acceptable here; pin the seed.
- `turns_per_run` generated **overdispersed** (negative binomial, not `rng.integers`), or `fit_negbinom` silently takes its degenerate fallback and the "calibrated" fit is the fallback.
- The same CSV ingested twice yields identical run features (B7).
- `scope_tags` preserved; `observed_models` reflects the data.
- Final report validates against the schema; `per_run` P80/P50 is materially wider than the period-level ratio (the D-A guarantee and the doc's 30× story).
- A second test runs `python -m engine.cli` as a subprocess via `sys.executable` with `cwd=REPO_ROOT`.

- [ ] Steps: write → run → full suite green → commit.

---

## Task E3 — Deployment runbook

**Files:** create `/home/jonathan-aulson/projects/cost-architect-gateway/worker/README.md`; modify `/home/jonathan-aulson/projects/cost-architect/README.md`.

Cover, in order: prerequisites; the three `wrangler.jsonc` vars to replace; a table of all ten secrets with what each is, where to get it, and the exact `wrangler secret put` command; deploy gated on `npm test && npx tsc --noEmit`; pointing `ui/config.js` at the Worker; smoke tests for `/api/estimate` and `/api/harvest` (**with the `X-Harvest-Admin-Token` header**); verifying committed CSVs reach `telemetry/` and the 07:00 UTC refit picks them up.

Plus these, which the reviews showed matter:
- **First real harvest:** a read-only KQL the operator runs in the portal to confirm `dependencies` carries `gen_ai.usage.*` **and which field actually holds the `[TRACE_META]` marker**. The shipped query reads `gen_ai.output.messages` — the model's *reply* — while the marker is embedded in what the caller *sends*, so it is very likely wrong and no row will match.
- **`archetype_map.yaml`:** every instrumented project needs an entry; unmapped projects are reported by the nightly refit and calibrate nothing.
- **Turnstile is fail-open** (D-J) and what enabling it requires.
- **Open decision D5:** which GitHub credential the harvester commits with (scoped PAT vs GitHub App). Record it as unresolved.
- **The unresolved integration question:** nothing connects the Accelerator-hosted persona to `engine/cli.py`, which is a local process. State it plainly rather than implying credentials are the last step.

Verify every credential-free command before committing.

- [ ] Steps: write → verify commands → commit in both repos.

---

## Self-Review

**Coverage:** R1→A1. F5→A4. R10/N11→B8. F1→B1. R2/R18/N3→B2. F2/R15→B3. R13→B4. R12/R16/N8→B5. R3→B6. F6→B7. Contract→C1/D4. D-F/D-G→C2. Entry point + task-id collision→C3. F7/R6→D1. R5→D2. R4→D3. N17→D4. Real-shape proof→E1. Runbook/I3/D5→E3.

**Deferred (spec records why):** A2 overflow, A3 tornado, epistemic uncertainty, E2 UI, E4 mirror, F9 documentation sourcing, `tool_result_size`'s `t=1` system/tools absorption, gateway `turnCounters` cross-batch scoping.

**Not achievable here:** ingesting real telemetry (no credential), and connecting the persona to the engine (unresolved design question, flagged in E3).

**Vacuity check against Constraint 11:** every Step 2 names a concrete expected failure. B5's calibration test asserts a *rate over 40 datasets*, not a single flaky boolean. A4 asserts mean scaling, not percentile linearity. A1's determinism test spans two **processes**. C3 asserts two nodes for the two-model case. None assert membership in a module constant.

**Type consistency:** `build_task_from_archetype(..., volume=)` in A4, C3, E1. `load_model_profiles(dir) -> dict` in C2, C3, E1. `build_report(simulation, archetype_docs, model_profiles, assumptions, *, estimate_id, generated_at, schema_version)` in C3, E1. `_check_drift(run_features, carried_forward: frozenset[str], now)` — one call site. `run_refit` returns `{records, unmapped, untagged_runs}` after B6; all 7 existing tests updated in that task. `fit_beta_scaled(values, weights, low, high)` is **positional** and **not** in `FEATURE_FITTERS`. `tornado` entries keep the engine's current `{assumption, variance, variance_share}` because A3 is deferred.
