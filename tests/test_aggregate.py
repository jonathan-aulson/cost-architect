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
