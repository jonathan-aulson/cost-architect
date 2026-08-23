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
