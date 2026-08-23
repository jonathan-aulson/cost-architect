"""Fit archetype distributions from harvested telemetry CSV files.

Reads every CSV under ``telemetry/``, groups the call-level rows into runs,
derives per-run features (turns_per_run, first_turn_input, output_per_turn,
reasoning_multiplier, cache_hit_rate, retry_rate, tool_result_size), fits a distribution per
feature for each archetype using a 90-day recency-weighted window, and writes
one YAML file per archetype into ``archetypes/``.

Expected telemetry CSV columns::

    run_id, parent_run_id, archetype, model_id, turn_index, retry_of,
    input_uncached, cache_write, cache_read, output, reasoning,
    tool_calls_count, timestamp

Each row is one call (turn). ``retry_of`` is empty/NaN for an original turn
and set to the ``turn_index`` it retries when the row represents a retry.

Reasoning convention (decision D-B): ``output`` is the BASE output and
EXCLUDES reasoning; ``reasoning`` is a separate figure, and is null (never 0)
when the source cannot observe it.

This module is a script with side effects (reads telemetry/, writes
archetypes/), so unlike engine/ it is not a pure function library -- but the
fitting math itself (feature derivation, weighting, distribution fitting) is
implemented as pure, independently testable functions.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
from typing import Any, Mapping

import numpy as np
import pandas as pd
import ruamel.yaml
import yaml
from scipy import stats

REQUIRED_COLUMNS = (
    "run_id",
    "parent_run_id",
    "archetype",
    "model_id",
    "turn_index",
    "retry_of",
    "input_uncached",
    "cache_write",
    "cache_read",
    "output",
    "reasoning",
    "tool_calls_count",
    "timestamp",
)

# Runs older than this are excluded from fitting entirely.
RECENCY_WINDOW_DAYS = 90
# Slack added to RECENCY_WINDOW_DAYS when deciding whether a telemetry FILE is
# worth opening at all, based on the date in its name. A file's name dates the
# harvest, not the calls inside it, so a nightly batch can carry rows from
# slightly before its own date; two days covers that and a late/retried run.
TELEMETRY_FILENAME_GRACE_DAYS = 2
# Identity of a single call. A harvester re-run, or two harvest windows that
# overlap, re-commits rows that are already on disk; concatenating them
# silently inflates turns_per_run for every affected run.
DEDUPE_KEY = ("run_id", "turn_index", "retry_of", "timestamp")
# Exponential recency weighting half-life within the window.
RECENCY_HALF_LIFE_DAYS = 30
# Window used for the KS drift check.
DRIFT_WINDOW_DAYS = 30
# Below this many runs (within the recency window) we keep prior/seeded params.
SAMPLE_SIZE_FLOOR = 30
DRIFT_P_THRESHOLD = 0.05
# Minimum recent-window sample count needed to bother running a KS test.
# Superseded by DRIFT_MIN_SAMPLE_PER_SIDE for the drift check itself; kept
# because it is part of this module's published surface.
MIN_DRIFT_SAMPLE = 5
# Minimum sample count on EACH side of the drift comparison. The two-sample
# KS test needs a usable empirical CDF on both sides, not just the recent
# one, so this takes precedence over MIN_DRIFT_SAMPLE (5) wherever the two
# would disagree.
DRIFT_MIN_SAMPLE_PER_SIDE = 20
# Ceiling on a fitted Beta's total concentration (a + b). A method-of-moments
# Beta fit has concentration = mean*(1-mean)/variance - 1, which diverges to
# infinity as the sample variance goes to zero -- and a zero-variance rate is
# the NORMAL case for retry_rate, which is identically 0.0 for every source
# that cannot mark a retry. Without this ceiling the fit either divides by
# zero or returns absurd parameters (a=2.2e31, b=2.2e37 on an all-zero
# sample) that no downstream sampler can use.
MAX_BETA_CONCENTRATION = 1000.0

# Fallback priors used when an archetype has never been calibrated and no
# existing seeded YAML file is found for it.
DEFAULT_SEED_FITTED = {
    "turns_per_run": {"dist": "negbinom", "r": 4, "p": 0.4},
    "first_turn_input": {"dist": "lognormal", "mu": math.log(1000) - 0.125, "sigma": 0.5},
    "output_per_turn": {"dist": "lognormal", "mu": math.log(500) - 0.125, "sigma": 0.5},
    "cache_hit_rate": {"dist": "beta", "a": 2, "b": 2},
    "retry_rate": {"dist": "beta", "a": 1, "b": 20},
    "tool_result_size": {"dist": "lognormal", "mu": math.log(500) - 0.125, "sigma": 0.5},
    # Matches the band every shipped archetypes/*.yaml uses. Needed as a
    # fallback because reasoning is unobservable for the primary production
    # feed, so this prior is what gets carried forward.
    "reasoning_multiplier": {"dist": "beta_scaled", "a": 2, "b": 5, "low": 1.0, "high": 3.0},
}

# Features that only carry signal when the SOURCE can observe them.
#
# `retry_of` is null for every source that cannot mark a retry (the gateway
# hardcodes it), so retry_rate is then identically 0. Anthropic does not break
# thinking out of output_tokens, so reasoning_multiplier is then identically
# 1.0. Fitting either produces a degenerate distribution -- a=1e-3, b=999.999,
# a spike on the single observed value -- which is not a measurement. It
# asserts "this never happens" with the authority of the word `calibrated`,
# and its CDF at the only observed value is 0, so the KS drift test returns
# D=1.0, p=0.0 and flags drift unconditionally on every nightly run (R13).
#
# When a conditional feature is flat, its prior is CARRIED FORWARD and named
# in the record's `carried_forward` list. A data gap must never be laundered
# into a calibrated fact.
CONDITIONAL_FEATURES = frozenset({"retry_rate", "reasoning_multiplier"})

# What counts as signal for each conditional feature: the value a source that
# cannot observe the thing reports for every single run.
_CONDITIONAL_DEGENERATE_VALUE = {
    "retry_rate": 0.0,
    "reasoning_multiplier": 1.0,
}


# `appinsights_20260601.csv` or `claude_code_2026-06-01.csv`. Bounded on both
# sides so a longer digit run (an id, a hash) is not mistaken for a date.
_FILENAME_DATE_RE = re.compile(r"(?<!\d)(\d{4})-?(\d{2})-?(\d{2})(?!\d)")


def _filename_date(path: str) -> pd.Timestamp | None:
    """The harvest date encoded in a telemetry filename, or None."""
    match = _FILENAME_DATE_RE.search(os.path.basename(path))
    if not match:
        return None
    try:
        return pd.Timestamp(
            year=int(match.group(1)), month=int(match.group(2)), day=int(match.group(3)), tz="UTC"
        )
    except ValueError:
        return None


def load_telemetry(telemetry_dir: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Load and concatenate the in-window CSV files under ``telemetry_dir``.

    Two things this does beyond concatenating:

    **Bounded read.** The harvester commits one CSV per source per night,
    forever, and every row older than RECENCY_WINDOW_DAYS is discarded later
    anyway. A file whose NAME dates it before the window (plus
    TELEMETRY_FILENAME_GRACE_DAYS) is therefore never opened. A file with no
    date in its name is always read -- an operator who hand-drops an export
    must not have it silently ignored. Note this bounds READ time and memory,
    not repository size: nothing prunes old CSVs, so `telemetry/` still grows
    without limit (spec R19). Pruning needs a retention decision nobody has
    made, and deleting committed telemetry is not reversible.

    **De-duplication.** Rows are de-duplicated on DEDUPE_KEY, keeping the
    first occurrence, so re-running the harvester or harvesting two
    overlapping windows cannot inflate turns_per_run.

    KNOWN LIMITATION (spec N13): the gateway scopes its `turnCounters` to a
    single harvest batch, so a conversation that crosses the cron boundary
    restarts at ``turn_index: 0``. That produces duplicate
    ``(run_id, turn_index)`` pairs with DIFFERENT timestamps, which this key
    deliberately keeps -- they are not detectably duplicates from here, and
    dropping them would discard real turns. Fixing it belongs in the
    gateway's normalizer, which needs a run-scoped counter.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    file_cutoff = now - pd.Timedelta(days=RECENCY_WINDOW_DAYS + TELEMETRY_FILENAME_GRACE_DAYS)

    paths = []
    for path in sorted(glob.glob(os.path.join(telemetry_dir, "*.csv"))):
        dated = _filename_date(path)
        if dated is not None and dated < file_cutoff:
            continue
        paths.append(path)

    if not paths:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    frames = [pd.read_csv(path) for path in paths]
    df = pd.concat(frames, ignore_index=True)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Telemetry CSVs are missing required columns: {sorted(missing)}")

    # format="ISO8601" is required, not cosmetic: without it pandas infers a
    # single format from the first row, so one CSV mixing whole-second and
    # sub-second stamps raises ValueError and takes the nightly refit down.
    # Application Insights emits both, so this is the ordinary shape of the
    # primary production feed.
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    # keep="first": the earliest file in sorted order wins, so the result does
    # not depend on how many times a batch was re-committed.
    df = df.drop_duplicates(subset=list(DEDUPE_KEY), keep="first").reset_index(drop=True)
    return df


def derive_run_features(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse call-level telemetry rows into one feature row per run_id.

    Feature derivation (per run, using only original, non-retry turns unless
    noted otherwise):

    - ``turns_per_run``: count of distinct original turns.
    - ``first_turn_input``: total input (uncached + cache_write + cache_read)
      of the turn_index==0 row.
    - ``output_per_turn``: mean BASE output per turn, EXCLUDING reasoning
      (decision D-B). engine/simulate.py treats output_per_turn as the
      pre-reasoning base and multiplies it by reasoning_multiplier, so
      fitting this from output + reasoning bills reasoning twice.
    - ``reasoning_multiplier``: mean of (output + reasoning) / output over
      turns with base output > 0; 1.0 when no reasoning was reported.
    - ``zero_output_turns``: count of turns that emitted no base output.
      Those turns are excluded from BOTH output_per_turn and
      reasoning_multiplier (see the comment in the loop below), so this
      column keeps the fact that they happened from being lost.
    - ``cache_hit_rate``: sum(cache_read) / sum(total input) across turns.
    - ``retry_rate``: retry rows / original turns for the run.
    - ``tool_result_size``: each turn's total input already bundles
      accumulated history (see engine/simulate.py's context-accumulation
      loop), so the marginal, newly-injected content at turn t is
      approximated as ``input[t] - (input[t-1] + output[t-1])`` (floored at
      0), averaged over turns 1..N-1. Single-turn runs fall back to using
      first_turn_input as the estimate, since there is no later turn to
      isolate the marginal contribution from.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "run_id",
                "archetype",
                "model_id",
                "timestamp",
                "turns_per_run",
                "first_turn_input",
                "output_per_turn",
                "reasoning_multiplier",
                "zero_output_turns",
                "cache_hit_rate",
                "retry_rate",
                "tool_result_size",
            ]
        )

    df = df.copy()
    # Coarse sources (e.g. Copilot org-level daily metrics, normalized with
    # archetype == "copilot_org_daily_coarse") intentionally null out
    # input_uncached/output since only a total_tokens_used aggregate is
    # available (see normalizeCopilotRecords in the gateway repo). Without
    # this filter those rows survive into total_input/total_output as NaN,
    # which then NaN-pollutes every derived feature for that "archetype" and
    # risks scipy fitting crashing or silently producing garbage params
    # during the unattended nightly refit. cache_write/cache_read/reasoning
    # are legitimately null for other, otherwise-usable vendor sources (e.g.
    # OpenAI-style usage has no "cache write" concept), so those are treated
    # as 0 rather than used to exclude a row.
    df = df.dropna(subset=["input_uncached", "output"])
    df[["cache_write", "cache_read", "reasoning"]] = df[["cache_write", "cache_read", "reasoning"]].fillna(0)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "run_id",
                "archetype",
                "model_id",
                "timestamp",
                "turns_per_run",
                "first_turn_input",
                "output_per_turn",
                "reasoning_multiplier",
                "zero_output_turns",
                "cache_hit_rate",
                "retry_rate",
                "tool_result_size",
            ]
        )
    df["total_input"] = df["input_uncached"] + df["cache_write"] + df["cache_read"]
    df["total_output"] = df["output"] + df["reasoning"]
    is_retry = df["retry_of"].notna()

    rows = []
    for run_id, run_df in df.groupby("run_id", sort=False):
        originals = run_df.loc[~is_retry.loc[run_df.index]].sort_values("turn_index")
        if originals.empty:
            continue

        inputs = originals["total_input"].to_numpy(dtype=float)
        # What enters the next turn's context (the engine folds base output
        # and reasoning together into accumulated_history), so the marginal
        # below must use it.
        total_outputs = originals["total_output"].to_numpy(dtype=float)
        # EXCLUDES reasoning: the engine treats output_per_turn as the
        # pre-reasoning base and multiplies by reasoning_multiplier.
        base_outputs = originals["output"].to_numpy(dtype=float)
        turns_per_run = len(originals)

        first_turn_input = float(inputs[0])

        # A turn that emitted only reasoning has no base output and an
        # undefined ratio. It must be excluded from BOTH statistics:
        # dropping it from the multiplier alone while still averaging its
        # zero into output_per_turn makes the reconstruction worse, not
        # better (10.5x understatement vs 8.4x -- spec N3).
        billable = base_outputs > 0
        zero_output_turns = int((~billable).sum())
        if billable.any():
            output_per_turn = float(np.mean(base_outputs[billable]))
            ratios = total_outputs[billable] / base_outputs[billable]
            reasoning_multiplier = float(np.mean(np.maximum(ratios, 1.0)))
        else:
            output_per_turn = 0.0
            reasoning_multiplier = 1.0

        total_input_sum = float(inputs.sum())
        cache_hit_rate = float(originals["cache_read"].sum() / total_input_sum) if total_input_sum > 0 else 0.0

        retry_count = int(is_retry.loc[run_df.index].sum())
        retry_rate = retry_count / turns_per_run if turns_per_run > 0 else 0.0

        if turns_per_run >= 2:
            marginal = np.maximum(inputs[1:] - (inputs[:-1] + total_outputs[:-1]), 0.0)
            tool_result_size = float(np.mean(marginal))
        else:
            tool_result_size = first_turn_input

        rows.append(
            {
                "run_id": run_id,
                "archetype": originals["archetype"].iloc[0],
                "model_id": originals["model_id"].iloc[0],
                "timestamp": originals["timestamp"].max(),
                "turns_per_run": turns_per_run,
                "first_turn_input": first_turn_input,
                "output_per_turn": output_per_turn,
                "reasoning_multiplier": reasoning_multiplier,
                "zero_output_turns": zero_output_turns,
                "cache_hit_rate": min(max(cache_hit_rate, 0.0), 1.0),
                "retry_rate": min(max(retry_rate, 0.0), 1.0),
                "tool_result_size": tool_result_size,
            }
        )

    return pd.DataFrame(rows)


def _recency_weights(timestamps: pd.Series, now: pd.Timestamp) -> np.ndarray:
    """Exponential recency weight (half-life RECENCY_HALF_LIFE_DAYS) for each
    timestamp; callers are expected to have already dropped rows older than
    the RECENCY_WINDOW_DAYS window."""
    age_days = (now - timestamps).dt.total_seconds() / 86400.0
    age_days = np.clip(age_days.to_numpy(dtype=float), 0.0, None)
    return 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)


def _weighted_mean_var(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    weight_sum = weights.sum()
    mean = float(np.sum(weights * values) / weight_sum)
    variance = float(np.sum(weights * (values - mean) ** 2) / weight_sum)
    return mean, variance


def fit_lognormal(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted moment fit of a lognormal distribution to strictly-positive
    token magnitudes: mu/sigma are the weighted mean/std of log(values)."""
    safe_values = np.clip(values, 1e-6, None)
    log_values = np.log(safe_values)
    mean, variance = _weighted_mean_var(log_values, weights)
    sigma = math.sqrt(max(variance, 1e-9))
    return {"dist": "lognormal", "mu": mean, "sigma": sigma}


def fit_negbinom(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted method-of-moments fit of a negative binomial to turn counts."""
    mean, variance = _weighted_mean_var(values, weights)
    mean = max(mean, 1e-6)
    if variance <= mean:
        # Underdispersed/degenerate: nudge variance up so r stays finite and
        # positive instead of fitting a near-Poisson process with r -> inf.
        variance = mean * 1.2
    r = mean**2 / (variance - mean)
    p = r / (r + mean)
    return {"dist": "negbinom", "r": float(r), "p": float(min(max(p, 1e-6), 1 - 1e-6))}


def fit_beta(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted method-of-moments fit of a Beta distribution to a [0, 1]
    rate (cache_hit_rate, retry_rate).

    The concentration is clamped to MAX_BETA_CONCENTRATION because it
    explodes as the sample variance approaches zero, and a constant rate is
    an ordinary input here rather than an edge case.
    """
    safe_values = np.clip(values, 1e-6, 1 - 1e-6)
    mean, variance = _weighted_mean_var(safe_values, weights)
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


# Top-level archetype keys that are hand-authored knowledge, not fit output.
# A calibration cycle must never overwrite one that already exists on disk.
# `scope_tags` is here because the shipped archetypes curate it
# (['agentic', 'coding', 'repo-size:medium', 'model:claude-sonnet-4']) and the
# refit used to replace it with the bare observed model list, so an archetype
# lost its routing guidance at exactly the moment it earned enough data to be
# trusted (spec F2). The observed model list is written to `observed_models`
# instead.
PRESERVED_KEYS = frozenset({"scope_tags", "routing_assumption"})

# Fallback support band for reasoning_multiplier when no prior is on disk.
# Matches the band every shipped archetypes/*.yaml uses.
DEFAULT_REASONING_BAND = (1.0, 3.0)


def fit_beta_scaled(values: np.ndarray, weights: np.ndarray, low: float, high: float) -> dict[str, float]:
    """Weighted moment fit of a Beta distribution on the band ``[low, high]``.

    ``low``/``high`` are POSITIONAL, and this fitter is deliberately NOT
    registered in FEATURE_FITTERS: that table dispatches as
    ``fitter(values, weights)``, so a fitter needing a band cannot live there
    (spec N7). ``refit_archetype`` calls this one explicitly.

    The band is taken from the EXISTING PRIOR, never from the sample. An
    ``observed_max * 1.05`` upper bound is not a statistic (spec R17): it
    grows with n, so the fitted support drifts upward on every refit of a
    stationary process; it is outlier-driven; it truncates the tail, so the
    engine can never sample above what has already been seen; and it makes
    upward drift invisible to the KS test by construction, because a
    ``high`` refit from older data alone saturates the CDF at 1.0 for any
    recent value above the older maximum.
    """
    span = float(high) - float(low)
    if span <= 0:
        raise ValueError(f"fit_beta_scaled needs high > low, got low={low!r} high={high!r}")
    scaled = np.clip((np.asarray(values, dtype=float) - float(low)) / span, 0.0, 1.0)
    spec = fit_beta(scaled, weights)
    return {
        "dist": "beta_scaled",
        "a": spec["a"],
        "b": spec["b"],
        "low": float(low),
        "high": float(high),
    }


# Maps a run-feature column name to (fitter, output feature key).
FEATURE_FITTERS = {
    "turns_per_run": fit_negbinom,
    "first_turn_input": fit_lognormal,
    "output_per_turn": fit_lognormal,
    "cache_hit_rate": fit_beta,
    "retry_rate": fit_beta,
    "tool_result_size": fit_lognormal,
}


# Features compared by the drift check. reasoning_multiplier is included even
# though it is fitted outside FEATURE_FITTERS -- the two-sample test needs no
# fitter, only two samples.
DRIFT_FEATURES = tuple(FEATURE_FITTERS) + ("reasoning_multiplier",)


def _distribution_cdf(spec: Mapping[str, Any]):
    dist = spec["dist"]
    if dist == "lognormal":
        return lambda x: stats.lognorm.cdf(x, s=spec["sigma"], scale=math.exp(spec["mu"]))
    if dist == "negbinom":
        return lambda x: stats.nbinom.cdf(x, n=spec["r"], p=spec["p"])
    if dist == "beta":
        return lambda x: stats.beta.cdf(x, a=spec["a"], b=spec["b"])
    if dist == "beta_scaled":
        low, high = float(spec["low"]), float(spec["high"])
        return lambda x: stats.beta.cdf(
            (np.asarray(x, dtype=float) - low) / (high - low), a=spec["a"], b=spec["b"]
        )
    raise ValueError(f"Unsupported distribution for KS test: {dist!r}")


def _check_drift(run_features: pd.DataFrame, carried_forward: frozenset[str], now: pd.Timestamp) -> bool:
    """Two-sample KS test of the most-recent-30-days sample against the older
    sample, flagging drift if any feature's p-value falls below
    DRIFT_P_THRESHOLD.

    This is a TWO-sample test on purpose. The original check fitted a
    distribution from the older data and ran a ONE-sample KS test of the
    recent sample against that fitted CDF. That is anti-conservative: the
    fitted parameters are estimated rather than known, so the null
    distribution of the statistic is not the tabulated one and the p-values
    are not uniform. Measured on 40 datasets drawn from a single stationary
    process, the flag rate was 0.475 against a nominal 0.05, and because the
    p-values are not uniform no multiplicity correction could rescue it
    (Benjamini-Hochberg measured 0.40; spec N8). `stats.ks_2samp` compares two
    empirical CDFs and needs no fitting at all, which restores per-feature
    calibration: measured 0.059 against nominal 0.05 across 200 stationary
    datasets, from 0.171.

    That alone is NOT enough, and the spec's claim that no multiplicity
    correction is needed does not survive measurement. An archetype is flagged
    if ANY of seven features flags, so a perfectly calibrated per-feature test
    still gives a dataset-level rate of 1 - 0.95^7 = 0.30 (measured 0.350).
    Benjamini-Hochberg is therefore applied ON TOP of the two-sample test --
    it failed previously only because the p-values it was fed were not
    uniform. Measured with both fixes in place: false-positive rate 0.035,
    and power against a 2-sigma shift 1.000 across 60 seeds.

    Recency weighting is deliberately not applied here: a two-sample KS test
    compares unweighted empirical distributions, and the recent/older split
    already does the time-scoping this check needs.

    Features named in ``carried_forward`` are SKIPPED. They were not fitted
    this cycle because the source cannot observe them, so both samples are a
    single repeated value and there is nothing to have drifted from (R13).
    """
    recent_cutoff = now - pd.Timedelta(days=DRIFT_WINDOW_DAYS)
    recent = run_features.loc[run_features["timestamp"] >= recent_cutoff]
    older = run_features.loc[run_features["timestamp"] < recent_cutoff]
    if len(recent) < DRIFT_MIN_SAMPLE_PER_SIDE or len(older) < DRIFT_MIN_SAMPLE_PER_SIDE:
        return False

    p_values = []
    for feature_name in DRIFT_FEATURES:
        if feature_name in carried_forward or feature_name not in run_features.columns:
            continue
        recent_sample = recent[feature_name].to_numpy(dtype=float)
        older_sample = older[feature_name].to_numpy(dtype=float)
        p_values.append(float(stats.ks_2samp(recent_sample, older_sample).pvalue))

    if not p_values:
        return False

    # Benjamini-Hochberg across the features tested. Sorting FLOATS, not
    # (feature, p) tuples -- the latter compares a tuple to a float and
    # raises TypeError (spec N8).
    ordered = np.sort(np.asarray(p_values, dtype=float))
    count = ordered.size
    thresholds = DRIFT_P_THRESHOLD * np.arange(1, count + 1) / count
    return bool(np.any(ordered <= thresholds))


def _round_trip_yaml() -> ruamel.yaml.YAML:
    """A ruamel round-trip loader/dumper.

    `yaml.safe_dump` destroys every comment in an archetype file (measured:
    6 comment lines -> 0 on the first calibration of
    `agentic_coding_medium_repo`). Those comments are the only place the
    provenance of the seeded priors is recorded, so losing them loses the
    reason anyone should believe the numbers.
    """
    y = ruamel.yaml.YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=2, offset=2)
    return y


def _load_existing_doc(archetypes_dir: str, archetype: str):
    """Load an archetype YAML in round-trip mode, or None if absent.

    The returned document carries its comments and formatting, so the writer
    can MUTATE IT IN PLACE and keep everything the refit did not touch.
    """
    path = os.path.join(archetypes_dir, f"{archetype}.yaml")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return _round_trip_yaml().load(f)


def _plain(value: Any) -> Any:
    """Deep-convert ruamel containers AND ruamel scalars to plain Python.

    Record values are handed to callers and to `yaml.safe_dump` in the
    dry-run path, neither of which should see a ruamel type.

    The scalar half matters as much as the container half. Round-trip mode
    loads `1.0` as `ruamel.yaml.scalarfloat.ScalarFloat` and `agentic` as a
    ruamel `ScalarString` so it can reproduce the original formatting, and
    `yaml.safe_dump` dispatches on the EXACT type: a subclass of `float`
    falls through to `represent_undefined` and raises
    `RepresenterError: ('cannot represent an object', 1.0)`. Every shipped
    archetype carries `reasoning_multiplier.low: 1.0`, and the primary
    production feed cannot observe reasoning, so that value is carried
    forward on the first real refit -- which made `refit.py --dry-run` crash
    on exactly the run an operator uses to preview a calibration.

    `bool` is checked before `int` because `bool` is a subclass of `int`.
    """
    if isinstance(value, Mapping):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    return value


def _load_existing_fitted(archetypes_dir: str, archetype: str) -> dict[str, Any] | None:
    existing = _load_existing_doc(archetypes_dir, archetype)
    if not existing:
        return None
    fitted = existing.get("fitted")
    return _plain(fitted) if fitted is not None else None


def _feature_is_observable(feature: str, run_features: pd.DataFrame) -> bool:
    """True if a conditional feature actually varies from its degenerate default.

    A non-conditional feature is always observable. A conditional one carries
    signal only if at least one run reports something other than the value a
    blind source would report for every run.
    """
    if feature not in CONDITIONAL_FEATURES:
        return True
    if feature not in run_features.columns or run_features.empty:
        return False
    values = run_features[feature].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return False
    return bool(np.any(values > _CONDITIONAL_DEGENERATE_VALUE[feature]))


def _reasoning_band(existing_fitted: Mapping[str, Any] | None) -> tuple[float, float]:
    """Support band for the reasoning_multiplier fit, taken from the prior."""
    spec = (existing_fitted or {}).get("reasoning_multiplier") or {}
    low = spec.get("low", DEFAULT_REASONING_BAND[0])
    high = spec.get("high", DEFAULT_REASONING_BAND[1])
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float))) or high <= low:
        return DEFAULT_REASONING_BAND
    return float(low), float(high)


def refit_archetype(
    archetype: str,
    run_features: pd.DataFrame,
    archetypes_dir: str,
    now: pd.Timestamp,
) -> dict[str, Any]:
    """Produce the YAML-ready record for a single archetype.

    The record is MERGED into any existing archetype document rather than
    replacing it: fitted keys the current cycle did not produce are carried
    forward from the prior and reported in ``carried_forward``, and
    hand-authored top-level keys (``PRESERVED_KEYS``) are left alone.
    """
    sample_size = len(run_features)
    observed_models = sorted(run_features["model_id"].dropna().unique().tolist())

    existing_doc = _load_existing_doc(archetypes_dir, archetype)
    existing = _plain(existing_doc.get("fitted")) if existing_doc and existing_doc.get("fitted") else None
    existing_tags = _plain(existing_doc.get("scope_tags")) if existing_doc else None
    scope_tags = existing_tags if existing_tags else observed_models

    if sample_size < SAMPLE_SIZE_FLOOR:
        provenance = "seeded"
        fitted = existing if existing is not None else dict(DEFAULT_SEED_FITTED)
        # Nothing was fitted this cycle, so every parameter is a prior.
        carried_forward = sorted(fitted)
        drift = False
    else:
        provenance = "calibrated"
        weights = _recency_weights(run_features["timestamp"], now)
        fitted = {
            feature: fitter(run_features[feature].to_numpy(dtype=float), weights)
            for feature, fitter in FEATURE_FITTERS.items()
            if _feature_is_observable(feature, run_features)
        }
        # reasoning_multiplier is fitted outside FEATURE_FITTERS because its
        # fitter needs a support band, which FEATURE_FITTERS' dispatch
        # signature cannot carry (spec N7). The band comes from the existing
        # prior so calibration cannot narrow the support -- see
        # fit_beta_scaled's docstring.
        if _feature_is_observable("reasoning_multiplier", run_features):
            low, high = _reasoning_band(existing)
            fitted["reasoning_multiplier"] = fit_beta_scaled(
                run_features["reasoning_multiplier"].to_numpy(dtype=float), weights, low, high
            )
        # Merge onto the prior instead of replacing it: a key the prior
        # carried but this cycle did not fit (e.g. a hand-authored
        # distribution with no fitter) survives, and is reported so nobody
        # mistakes a carried-forward prior for a fresh measurement.
        newly_fitted = fitted
        # DEFAULT_SEED_FITTED backstops a conditional feature that was never
        # observable and has no prior on disk, so the archetype still carries
        # a usable (and honestly labelled) parameter for it.
        prior = {**DEFAULT_SEED_FITTED, **(existing or {})}
        carried_forward = sorted(k for k in prior if k not in newly_fitted)
        fitted = {**prior, **newly_fitted}
        drift = _check_drift(run_features, frozenset(carried_forward), now)

    return {
        "archetype": archetype,
        "scope_tags": scope_tags,
        "observed_models": observed_models,
        "sample_size": sample_size,
        "provenance": provenance,
        "fitted": fitted,
        "carried_forward": carried_forward,
        "last_refit": now.isoformat(),
        "drift": drift,
    }


DEFAULT_ARCHETYPE_MAP_PATH = "archetype_map.yaml"


def load_archetype_map(path: str = DEFAULT_ARCHETYPE_MAP_PATH) -> dict[str, str]:
    """Load the versioned project -> archetype map (decision D-C).

    Returns ``{}`` when the file does not exist: a missing map is not an
    error, because a tag that already names an archetype file maps to itself
    and needs no entry.
    """
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    projects = doc.get("projects") or {}
    if not isinstance(projects, Mapping):
        raise ValueError(f"{path}: `projects` must be a mapping of project tag -> archetype name")
    return {str(k): str(v) for k, v in projects.items()}


def _resolve_archetype(tag: str, archetype_map: Mapping[str, str], archetypes_dir: str) -> str | None:
    """Resolve a telemetry tag to an archetype name, or None if unmapped.

    A tag that already names a file in ``archetypes/`` maps to itself, so an
    explicit entry is only needed for a genuine project tag.
    """
    if tag in archetype_map:
        return archetype_map[tag]
    if os.path.exists(os.path.join(archetypes_dir, f"{tag}.yaml")):
        return tag
    return None


def _write_archetype(archetypes_dir: str, archetype: str, record: Mapping[str, Any]) -> None:
    """Merge ``record`` into the archetype's YAML document, in place.

    The existing document is loaded in ruamel round-trip mode and MUTATED,
    so comments, key order, block scalars, and any key the record does not
    mention all survive. Keys in PRESERVED_KEYS that already exist are left
    untouched -- they are hand-authored knowledge, not fit output.
    """
    path = os.path.join(archetypes_dir, f"{archetype}.yaml")
    yaml_rt = _round_trip_yaml()
    doc = _load_existing_doc(archetypes_dir, archetype)
    if doc is None:
        doc = ruamel.yaml.comments.CommentedMap()

    for key, value in record.items():
        if key in PRESERVED_KEYS and key in doc and doc[key]:
            continue
        doc[key] = value

    with open(path, "w", encoding="utf-8") as f:
        yaml_rt.dump(doc, f)


def run_refit(
    telemetry_dir: str = "telemetry",
    archetypes_dir: str = "archetypes",
    dry_run: bool = False,
    now: pd.Timestamp | None = None,
    archetype_map_path: str = DEFAULT_ARCHETYPE_MAP_PATH,
) -> dict[str, Any]:
    """End-to-end refit: load telemetry, derive features, fit per archetype,
    and write (or, if dry_run, just return) the archetype YAML records.

    Telemetry tags are PROJECT names, not archetype names (spec R3), so every
    tag is resolved through ``archetype_map_path`` first. Returns::

        {
            "records": {archetype_name: record, ...},
            "unmapped": {tag: run_count, ...},
            "untagged_runs": int,
        }

    ``unmapped`` and ``untagged_runs`` exist so a project nobody mapped, and a
    feed that lost its tag, are REPORTED rather than silently dropped -- the
    previous `.dropna()` made both indistinguishable from "no telemetry".
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    archetype_map = load_archetype_map(archetype_map_path)

    df = load_telemetry(telemetry_dir, now=now)
    run_features = derive_run_features(df)

    window_cutoff = now - pd.Timedelta(days=RECENCY_WINDOW_DAYS)
    windowed = run_features.loc[run_features["timestamp"] >= window_cutoff] if not run_features.empty else run_features

    untagged_runs = 0
    unmapped: dict[str, int] = {}
    grouped: dict[str, list[pd.DataFrame]] = {}

    if not windowed.empty:
        untagged_runs = int(windowed["archetype"].isna().sum())
        for tag in sorted(windowed["archetype"].dropna().unique().tolist()):
            tag_runs = windowed.loc[windowed["archetype"] == tag]
            archetype = _resolve_archetype(str(tag), archetype_map, archetypes_dir)
            if archetype is None:
                unmapped[str(tag)] = int(len(tag_runs))
                continue
            grouped.setdefault(archetype, []).append(tag_runs)

    records: dict[str, dict[str, Any]] = {}
    for archetype in sorted(grouped):
        # Several project tags can legitimately map onto one archetype.
        archetype_runs = pd.concat(grouped[archetype], ignore_index=True)
        records[archetype] = refit_archetype(archetype, archetype_runs, archetypes_dir, now)

    if dry_run:
        for archetype, record in records.items():
            print(f"--- {archetype}.yaml (dry-run, not written) ---")
            print(yaml.safe_dump(record, sort_keys=False))
    else:
        os.makedirs(archetypes_dir, exist_ok=True)
        for archetype, record in records.items():
            _write_archetype(archetypes_dir, archetype, record)

    return {"records": records, "unmapped": unmapped, "untagged_runs": untagged_runs}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code.

    Exit-code contract, which the nightly GitHub Action depends on:

    * **0** when there was nothing to do (no telemetry in the window), and
      when at least one archetype was calibrated -- even if some tags were
      unmapped. An unmapped project is a configuration gap that a human fixes
      by editing `archetype_map.yaml`; failing the job for it would make the
      nightly Action red from day one, when no project is mapped yet, and a
      permanently-red job is a job nobody reads.
    * **non-zero** only when there WERE runs in the window and NOT ONE record
      was written. That is the case worth waking someone for: telemetry is
      arriving and none of it is reaching an archetype.

    Unmapped tags and untagged runs are always printed by name with their run
    counts, so "loudly reported" does not depend on the exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-dir", default="telemetry", help="Directory of telemetry CSV files.")
    parser.add_argument("--archetypes-dir", default="archetypes", help="Directory to write archetype YAML files to.")
    parser.add_argument(
        "--archetype-map",
        default=DEFAULT_ARCHETYPE_MAP_PATH,
        help="Versioned project -> archetype map (decision D-C).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written without writing any files.",
    )
    args = parser.parse_args(argv)

    result = run_refit(
        telemetry_dir=args.telemetry_dir,
        archetypes_dir=args.archetypes_dir,
        dry_run=args.dry_run,
        archetype_map_path=args.archetype_map,
    )

    records = result["records"]
    unmapped = result["unmapped"]
    untagged_runs = result["untagged_runs"]

    print(f"Calibrated {len(records)} archetype(s): {sorted(records) or '(none)'}")

    if unmapped:
        total_unmapped = sum(unmapped.values())
        print(
            f"WARNING: {total_unmapped} run(s) carried a tag with no archetype mapping "
            f"and calibrated NOTHING. Add an entry to {args.archetype_map} for each:",
            file=sys.stderr,
        )
        for tag, count in sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {tag}: {count} run(s)", file=sys.stderr)
    if untagged_runs:
        print(
            f"WARNING: {untagged_runs} run(s) in the window carried NO archetype/project tag "
            "at all and calibrated nothing. Check the [TRACE_META] marker in the harvester.",
            file=sys.stderr,
        )

    mapped_runs = sum(int(record["sample_size"]) for record in records.values())
    total_runs = mapped_runs + sum(unmapped.values()) + untagged_runs
    if total_runs > 0 and not records:
        print(
            f"ERROR: {total_runs} run(s) in the window, but not one archetype was written. "
            "Telemetry is arriving and none of it reaches an archetype.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

