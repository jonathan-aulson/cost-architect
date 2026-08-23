"""Tests for refit.refit: telemetry loading, per-run feature derivation,
distribution fitting, the sample-size floor, KS-based drift detection, and
the --dry-run flag. All synthetic telemetry is generated in-test so nothing
here touches the real telemetry/ or archetypes/ directories.
"""

import glob
import math
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

import refit.refit as refit_module
from refit.refit import (
    DEFAULT_SEED_FITTED,
    SAMPLE_SIZE_FLOOR,
    _feature_is_observable,
    derive_run_features,
    load_telemetry,
    run_refit,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _refit_records(tmp_path, telemetry_dir, archetypes_dir, *, dry_run=False, now):
    """Run a refit with an IDENTITY project -> archetype map.

    Every test below this line uses a synthetic tag (`busy_archetype`,
    `stable_archetype`, ...) that names no shipped archetype file, so after
    B6 each one would be reported as an unmapped project and calibrate
    nothing. An identity map -- every observed tag mapped to itself -- keeps
    them testing the fitting behaviour they were written to test, rather than
    accidentally testing the tag resolver.
    """
    tags = set()
    for csv_path in sorted(glob.glob(os.path.join(str(telemetry_dir), "*.csv"))):
        column = pd.read_csv(csv_path)["archetype"].dropna().unique().tolist()
        tags.update(str(tag) for tag in column)
    map_path = _write_map(tmp_path, {tag: tag for tag in sorted(tags)}, name="identity_map.yaml")
    result = run_refit(
        str(telemetry_dir), str(archetypes_dir), dry_run=dry_run, now=now,
        archetype_map_path=map_path,
    )
    return result["records"]


BASE_COLUMNS = [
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
]


def _build_run_rows(
    run_id,
    archetype,
    model_id,
    timestamp,
    turns,
    first_input,
    per_turn_output,
    tool_result,
    cache_hit_rate,
    n_retries=0,
    per_turn_reasoning=0.0,
):
    """Build call-level telemetry rows for one run with deterministic,
    reconstructible features:

    - turns_per_run == turns
    - first_turn_input == first_input
    - output_per_turn == per_turn_output (constant BASE output across turns,
      excluding reasoning -- see decision D-B)
    - reasoning_multiplier == (per_turn_output + per_turn_reasoning) /
      per_turn_output
    - tool_result_size == tool_result (constant marginal growth per turn).
      Context accumulates base output AND reasoning, so the row-to-row input
      growth is per_turn_output + per_turn_reasoning + tool_result.
    - cache_hit_rate == cache_hit_rate (same split fraction every turn)
    - retry_rate == n_retries / turns
    """
    rows = []
    current_input = first_input
    for t in range(turns):
        cache_read = cache_hit_rate * current_input
        remainder = current_input - cache_read
        cache_write = remainder / 2.0
        input_uncached = remainder / 2.0
        rows.append(
            {
                "run_id": run_id,
                "parent_run_id": None,
                "archetype": archetype,
                "model_id": model_id,
                "turn_index": t,
                "retry_of": None,
                "input_uncached": input_uncached,
                "cache_write": cache_write,
                "cache_read": cache_read,
                "output": per_turn_output,
                "reasoning": per_turn_reasoning,
                "tool_calls_count": 1,
                "timestamp": timestamp,
            }
        )
        current_input = current_input + per_turn_output + per_turn_reasoning + tool_result

    for i in range(n_retries):
        rows.append(
            {
                "run_id": run_id,
                "parent_run_id": None,
                "archetype": archetype,
                "model_id": model_id,
                "turn_index": i % turns,
                "retry_of": i % turns,
                "input_uncached": 10.0,
                "cache_write": 0.0,
                "cache_read": 0.0,
                "output": 10.0,
                "reasoning": 0.0,
                "tool_calls_count": 1,
                "timestamp": timestamp,
            }
        )
    return rows


def test_derive_run_features_matches_construction():
    """A hand-built 3-turn run with 1 retry should yield exactly the
    features it was constructed from."""
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = _build_run_rows(
        run_id="run-1",
        archetype="demo",
        model_id="model-x",
        timestamp=now,
        turns=3,
        first_input=1000.0,
        per_turn_output=200.0,
        tool_result=150.0,
        cache_hit_rate=0.4,
        n_retries=1,
    )
    df = pd.DataFrame(rows)
    features = derive_run_features(df)

    assert len(features) == 1
    row = features.iloc[0]
    assert row["turns_per_run"] == 3
    assert row["first_turn_input"] == pytest.approx(1000.0)
    assert row["output_per_turn"] == pytest.approx(200.0)
    assert row["cache_hit_rate"] == pytest.approx(0.4, abs=1e-6)
    assert row["retry_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert row["tool_result_size"] == pytest.approx(150.0, abs=1e-6)


def test_derive_run_features_drops_coarse_rows_missing_input_or_output():
    """Rows from a coarse source (e.g. Copilot org-level daily metrics, which
    null out input_uncached/output since only a daily total is available)
    must be excluded entirely rather than NaN-polluting derived features or
    crashing the distribution fitters."""
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    coarse_rows = [
        {
            "run_id": "coarse-run-1",
            "parent_run_id": None,
            "archetype": "copilot_org_daily_coarse",
            "model_id": "unknown",
            "turn_index": 0,
            "retry_of": None,
            "input_uncached": None,
            "cache_write": None,
            "cache_read": None,
            "output": None,
            "reasoning": None,
            "tool_calls_count": None,
            "timestamp": now,
        }
    ]
    good_rows = _build_run_rows(
        run_id="run-good",
        archetype="demo",
        model_id="model-x",
        timestamp=now,
        turns=2,
        first_input=500.0,
        per_turn_output=100.0,
        tool_result=50.0,
        cache_hit_rate=0.3,
    )
    df = pd.DataFrame(coarse_rows + good_rows)

    features = derive_run_features(df)

    assert set(features["run_id"]) == {"run-good"}
    assert not features.isna().any().any()


def test_load_telemetry_concatenates_all_csvs(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")

    rows_a = _build_run_rows("run-a", "demo", "model-x", now, 2, 500.0, 100.0, 50.0, 0.3)
    rows_b = _build_run_rows("run-b", "demo", "model-x", now, 2, 600.0, 110.0, 60.0, 0.3)
    pd.DataFrame(rows_a)[BASE_COLUMNS].to_csv(telemetry_dir / "batch1.csv", index=False)
    pd.DataFrame(rows_b)[BASE_COLUMNS].to_csv(telemetry_dir / "batch2.csv", index=False)

    df = load_telemetry(str(telemetry_dir))
    assert set(df["run_id"]) == {"run-a", "run-b"}
    assert len(df) == 4  # 2 turns each, no retries


def _write_runs_csv(
    telemetry_dir,
    filename,
    archetype,
    model_id,
    rng,
    now,
    count,
    days_ago=0.0,
    retries=True,
    reasoning=False,
):
    rows = []
    for i in range(count):
        # Real variance in turn count (not a fixed value) so a negbinom fit
        # against these samples is statistically meaningful. A higher mean
        # turn count also gives retry_rate/tool_result_size features finer
        # granularity, avoiding zero-inflated ties that would otherwise make
        # a smooth Beta/lognormal KS comparison unstable at n=20.
        turns = int(rng.negative_binomial(n=20, p=0.5)) + 5
        first_input = float(rng.lognormal(mean=8.5, sigma=0.4))
        output = float(rng.lognormal(mean=6.0, sigma=0.3))
        tool_result = float(rng.lognormal(mean=6.5, sigma=0.35))
        cache_hit_rate = float(np.clip(rng.beta(5, 3), 0.0, 1.0))
        retry_prob = float(np.clip(rng.beta(3, 17), 0.0, 1.0))
        n_retries = int(rng.binomial(turns, retry_prob)) if retries else 0
        # A source that cannot break thinking out of its output total reports
        # no reasoning at all -- the default here, matching every Anthropic
        # feed. `reasoning=True` models a source that can.
        per_turn_reasoning = float(output * rng.uniform(0.1, 0.8)) if reasoning else 0.0
        timestamp = now - pd.Timedelta(days=days_ago)
        rows.extend(
            _build_run_rows(
                run_id=f"{filename}-{i}",
                archetype=archetype,
                model_id=model_id,
                timestamp=timestamp,
                turns=turns,
                first_input=first_input,
                per_turn_output=output,
                tool_result=tool_result,
                cache_hit_rate=cache_hit_rate,
                n_retries=n_retries,
                per_turn_reasoning=per_turn_reasoning,
            )
        )
    pd.DataFrame(rows)[BASE_COLUMNS].to_csv(telemetry_dir / filename, index=False)


def test_sample_below_floor_is_seeded_and_keeps_existing_params(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(1)

    assert SAMPLE_SIZE_FLOOR == 30
    _write_runs_csv(telemetry_dir, "small.csv", "sparse_archetype", "model-x", rng, now, count=10)

    existing_fitted = {
        "turns_per_run": {"dist": "negbinom", "r": 99, "p": 0.99},
        "first_turn_input": {"dist": "lognormal", "mu": 1.23, "sigma": 0.45},
        "output_per_turn": {"dist": "lognormal", "mu": 1.0, "sigma": 0.2},
        "cache_hit_rate": {"dist": "beta", "a": 1.0, "b": 1.0},
        "retry_rate": {"dist": "beta", "a": 1.0, "b": 1.0},
        "tool_result_size": {"dist": "lognormal", "mu": 1.0, "sigma": 0.2},
    }
    existing_path = archetypes_dir / "sparse_archetype.yaml"
    with open(existing_path, "w") as f:
        yaml.safe_dump(
            {
                "archetype": "sparse_archetype",
                "scope_tags": ["model-x"],
                "sample_size": 999,
                "provenance": "calibrated",
                "fitted": existing_fitted,
                "last_refit": "2020-01-01T00:00:00+00:00",
                "drift": False,
            },
            f,
        )

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["sparse_archetype"]
    assert record["provenance"] == "seeded"
    assert record["sample_size"] == 10
    assert record["fitted"] == existing_fitted

    with open(existing_path) as f:
        written = yaml.safe_load(f)
    assert written["provenance"] == "seeded"
    assert written["fitted"] == existing_fitted


def test_sample_below_floor_without_existing_file_uses_default_seed(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(2)

    _write_runs_csv(telemetry_dir, "small.csv", "brand_new_archetype", "model-x", rng, now, count=5)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["brand_new_archetype"]
    assert record["provenance"] == "seeded"
    assert record["sample_size"] == 5
    assert record["fitted"] == DEFAULT_SEED_FITTED


def test_sample_at_or_above_floor_is_calibrated_with_reasonable_fits(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(3)

    _write_runs_csv(telemetry_dir, "large.csv", "busy_archetype", "model-x", rng, now, count=60)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["busy_archetype"]
    assert record["provenance"] == "calibrated"
    assert record["sample_size"] == 60

    fitted = record["fitted"]

    true_first_input_mean = math.exp(8.5 + 0.4**2 / 2)
    fitted_first_input_mean = math.exp(fitted["first_turn_input"]["mu"] + fitted["first_turn_input"]["sigma"] ** 2 / 2)
    assert fitted_first_input_mean == pytest.approx(true_first_input_mean, rel=0.35)

    true_cache_hit_mean = 5 / (5 + 3)
    fitted_cache_hit_mean = fitted["cache_hit_rate"]["a"] / (fitted["cache_hit_rate"]["a"] + fitted["cache_hit_rate"]["b"])
    assert fitted_cache_hit_mean == pytest.approx(true_cache_hit_mean, rel=0.35)

    true_turns_mean = 20 * (1 - 0.5) / 0.5 + 5  # negative_binomial(n=20, p=0.5) + 5 floor
    fitted_turns_mean = fitted["turns_per_run"]["r"] * (1 - fitted["turns_per_run"]["p"]) / fitted["turns_per_run"]["p"]
    assert fitted_turns_mean == pytest.approx(true_turns_mean, rel=0.35)

    # Written YAML file matches the returned record and parses back cleanly.
    with open(archetypes_dir / "busy_archetype.yaml") as f:
        written = yaml.safe_load(f)
    assert written["archetype"] == "busy_archetype"
    assert written["provenance"] == "calibrated"
    assert written["scope_tags"] == ["model-x"]


def test_recency_window_excludes_runs_older_than_90_days(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(4)

    _write_runs_csv(telemetry_dir, "recent.csv", "windowed_archetype", "model-x", rng, now, count=35, days_ago=10)
    _write_runs_csv(telemetry_dir, "old.csv", "windowed_archetype", "model-x", rng, now, count=50, days_ago=200)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["windowed_archetype"]
    # Only the 35 recent runs should count; the 50 stale runs are excluded.
    assert record["sample_size"] == 35
    assert record["provenance"] == "calibrated"


def test_drift_flagged_when_recent_window_diverges(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(5)

    # 60 stable historical runs (60-90 days old, inside the 90-day window but
    # outside the 30-day drift-check window).
    _write_runs_csv(telemetry_dir, "history.csv", "drifting_archetype", "model-x", rng, now, count=60, days_ago=70)
    # 20 very recent runs with a wildly different (10x larger) magnitude.
    recent_rows = []
    for i in range(20):
        recent_rows.extend(
            _build_run_rows(
                run_id=f"recent-{i}",
                archetype="drifting_archetype",
                model_id="model-x",
                timestamp=now - pd.Timedelta(days=2),
                turns=8,
                first_input=float(rng.lognormal(mean=8.5 + math.log(10), sigma=0.4)),
                per_turn_output=float(rng.lognormal(mean=6.0, sigma=0.3)),
                tool_result=float(rng.lognormal(mean=6.5, sigma=0.35)),
                cache_hit_rate=float(np.clip(rng.beta(5, 3), 0.0, 1.0)),
                n_retries=0,
            )
        )
    pd.DataFrame(recent_rows)[BASE_COLUMNS].to_csv(telemetry_dir / "recent.csv", index=False)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["drifting_archetype"]
    assert record["provenance"] == "calibrated"
    assert record["drift"] is True


def test_stable_archetype_has_no_drift(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(6)

    # All 60 runs drawn from the same distribution, spread across the window.
    _write_runs_csv(telemetry_dir, "history.csv", "stable_archetype", "model-x", rng, now, count=40, days_ago=70)
    _write_runs_csv(telemetry_dir, "recent.csv", "stable_archetype", "model-x", rng, now, count=20, days_ago=2)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["stable_archetype"]
    assert record["provenance"] == "calibrated"
    assert record["drift"] is False


def test_dry_run_does_not_write_files(tmp_path, capsys):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(7)

    _write_runs_csv(telemetry_dir, "large.csv", "dry_run_archetype", "model-x", rng, now, count=40)

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=True, now=now)

    assert "dry_run_archetype" in records
    assert list(archetypes_dir.iterdir()) == []

    captured = capsys.readouterr()
    assert "dry_run_archetype" in captured.out
    assert "dry-run, not written" in captured.out


# --- B1: fit_beta must never crash on a degenerate (constant) rate ---------
#
# retry_rate is identically 0.0 for every harvested run today (the gateway
# hardcodes retry_of: null), so the nightly refit hits this path on its very
# first real dataset.


def test_fit_beta_survives_a_constant_rate():
    values = np.full(50, 0.5)
    weights = np.ones(50)

    spec = refit_module.fit_beta(values, weights)

    assert spec["dist"] == "beta"
    assert math.isfinite(spec["a"]) and math.isfinite(spec["b"])
    assert spec["a"] > 0 and spec["b"] > 0
    assert spec["a"] + spec["b"] <= refit_module.MAX_BETA_CONCENTRATION + 1e-6
    # A constant 0.5 has zero variance, so the fit collapses onto the mean at
    # the concentration ceiling: a == b == MAX_BETA_CONCENTRATION / 2.
    assert spec["a"] == pytest.approx(500.0)
    assert spec["b"] == pytest.approx(500.0)


def test_fit_beta_survives_an_all_zero_rate():
    values = np.zeros(60)
    weights = np.ones(60)

    spec = refit_module.fit_beta(values, weights)

    assert math.isfinite(spec["a"]) and math.isfinite(spec["b"])
    assert spec["a"] > 0 and spec["b"] > 0
    assert spec["a"] + spec["b"] <= refit_module.MAX_BETA_CONCENTRATION + 1e-6
    assert spec["a"] == pytest.approx(1e-3, abs=1e-9)
    assert spec["b"] == pytest.approx(999.999, abs=1e-3)
    # Mean is pinned essentially at zero, not at some fabricated midpoint.
    assert spec["a"] / (spec["a"] + spec["b"]) < 1e-5


def test_fit_beta_still_recovers_a_dispersed_sample():
    """The clamp must not distort a genuine, well-dispersed fit."""
    rng = np.random.default_rng(20260823)
    values = rng.beta(2, 5, size=5000)
    weights = np.ones(5000)

    spec = refit_module.fit_beta(values, weights)

    fitted_mean = spec["a"] / (spec["a"] + spec["b"])
    assert fitted_mean == pytest.approx(2 / 7, rel=0.05)
    assert spec["a"] + spec["b"] < refit_module.MAX_BETA_CONCENTRATION
    assert math.isfinite(spec["a"]) and math.isfinite(spec["b"])
    assert spec["a"] > 0 and spec["b"] > 0


# --- B2: one reasoning-token convention (decision D-B) --------------------
#
# `output` is the BASE output, EXCLUDING reasoning. `reasoning` is a separate
# figure. The engine treats output_per_turn as the pre-reasoning base and
# multiplies it by reasoning_multiplier, so fitting output_per_turn from
# base + reasoning double-counts reasoning on every calibrated archetype.


def test_output_per_turn_excludes_reasoning_and_multiplier_carries_it():
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = _build_run_rows(
        run_id="run-r",
        archetype="demo",
        model_id="model-x",
        timestamp=now,
        turns=3,
        first_input=1000.0,
        per_turn_output=100.0,
        tool_result=150.0,
        cache_hit_rate=0.4,
        per_turn_reasoning=50.0,
    )
    features = derive_run_features(pd.DataFrame(rows))

    row = features.iloc[0]
    # Base output only. Fitting 150.0 here and then multiplying by the
    # reasoning multiplier in the engine bills reasoning twice.
    assert row["output_per_turn"] == pytest.approx(100.0)
    assert row["reasoning_multiplier"] == pytest.approx(1.5)
    assert row["zero_output_turns"] == 0
    # The marginal still uses TOTAL output, because base + reasoning is what
    # actually entered the next turn's context.
    assert row["tool_result_size"] == pytest.approx(150.0, abs=1e-6)


def test_reasoning_multiplier_is_one_when_the_source_reports_no_reasoning():
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = _build_run_rows(
        run_id="run-noreason",
        archetype="demo",
        model_id="model-x",
        timestamp=now,
        turns=4,
        first_input=800.0,
        per_turn_output=200.0,
        tool_result=100.0,
        cache_hit_rate=0.5,
    )
    features = derive_run_features(pd.DataFrame(rows))

    row = features.iloc[0]
    assert row["reasoning_multiplier"] == pytest.approx(1.0)
    assert row["output_per_turn"] == pytest.approx(200.0)
    assert row["zero_output_turns"] == 0


def test_pure_reasoning_turn_is_excluded_from_both_statistics():
    """Spec N3. A turn that emitted only reasoning has no base output and an
    undefined ratio. Dropping it from the multiplier while still averaging its
    zero into output_per_turn makes the reconstruction WORSE (10.5x
    understatement) than leaving both in (8.4x). It must be excluded from
    BOTH -- and the fact that it happened must be recorded, not discarded.
    """
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = [
        {
            "run_id": "run-thinky",
            "parent_run_id": None,
            "archetype": "demo",
            "model_id": "model-x",
            "turn_index": 0,
            "retry_of": None,
            "input_uncached": 1000.0,
            "cache_write": 0.0,
            "cache_read": 0.0,
            "output": 100.0,
            "reasoning": 0.0,
            "tool_calls_count": 1,
            "timestamp": now,
        },
        {
            "run_id": "run-thinky",
            "parent_run_id": None,
            "archetype": "demo",
            "model_id": "model-x",
            "turn_index": 1,
            "retry_of": None,
            "input_uncached": 1200.0,
            "cache_write": 0.0,
            "cache_read": 0.0,
            "output": 0.0,
            "reasoning": 950.0,
            "tool_calls_count": 1,
            "timestamp": now,
        },
    ]
    features = derive_run_features(pd.DataFrame(rows))

    row = features.iloc[0]
    assert row["output_per_turn"] == pytest.approx(100.0)
    assert row["reasoning_multiplier"] == pytest.approx(1.0)
    # The dropped turn is reported, not silently lost.
    assert row["zero_output_turns"] == 1

    reconstructed = row["output_per_turn"] * row["reasoning_multiplier"]
    billable_mean_total_output = 100.0  # mean of (base + reasoning) over billable turns
    assert reconstructed == pytest.approx(billable_mean_total_output, rel=0.10)


def test_fit_beta_scaled_recovers_a_known_band():
    """`high` comes from the existing prior, not the sample maximum (R17):
    a sample max grows with n, is outlier-driven, and truncates the tail so
    the engine can never sample above what has already been observed."""
    rng = np.random.default_rng(4242)
    values = 1.0 + 2.0 * rng.beta(2, 5, size=5000)
    weights = np.ones(5000)

    spec = refit_module.fit_beta_scaled(values, weights, 1.0, 3.0)

    assert spec["dist"] == "beta_scaled"
    assert spec["low"] == 1.0
    assert spec["high"] == 3.0
    fitted_mean = spec["low"] + (spec["high"] - spec["low"]) * spec["a"] / (spec["a"] + spec["b"])
    assert fitted_mean == pytest.approx(1.0 + 2.0 * 2 / 7, rel=0.05)


def test_fit_beta_scaled_survives_a_constant_input():
    spec = refit_module.fit_beta_scaled(np.full(40, 1.0), np.ones(40), 1.0, 3.0)

    assert math.isfinite(spec["a"]) and math.isfinite(spec["b"])
    assert spec["a"] > 0 and spec["b"] > 0
    assert spec["low"] == 1.0 and spec["high"] == 3.0


def test_calibrated_archetype_fits_reasoning_multiplier_from_the_prior_band(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(31)

    _write_runs_csv(
        telemetry_dir, "large.csv", "reasoning_archetype", "model-x", rng, now,
        count=45, reasoning=True,
    )

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)
    fitted = records["reasoning_archetype"]["fitted"]

    assert fitted["reasoning_multiplier"]["dist"] == "beta_scaled"
    # No prior on disk for this archetype: fall back to the band the shipped
    # archetypes/*.yaml use.
    assert fitted["reasoning_multiplier"]["low"] == 1.0
    assert fitted["reasoning_multiplier"]["high"] == 3.0


# --- B3: merge into archetypes, never destroy hand-authored knowledge ------


def _comment_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line for line in f if line.lstrip().startswith("#")]


def test_calibration_preserves_comments_and_curated_knowledge(tmp_path):
    """Spec F2/R15. `yaml.safe_dump` erased every comment on first
    calibration (6 -> 0) and replaced the curated scope_tags with the observed
    model list, so the moment an archetype earned enough data to be trusted it
    lost its routing guidance and the provenance of its seeded numbers.
    """
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(51)

    shipped = os.path.join(REPO_ROOT, "archetypes", "agentic_coding_medium_repo.yaml")
    target = archetypes_dir / "agentic_coding_medium_repo.yaml"
    shutil.copyfile(shipped, target)

    before_comments = _comment_lines(target)
    assert len(before_comments) == 6
    before_doc = yaml.safe_load(target.read_text(encoding="utf-8"))

    _write_runs_csv(
        telemetry_dir, "big.csv", "agentic_coding_medium_repo", "model-x", rng, now, count=45
    )
    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    assert records["agentic_coding_medium_repo"]["provenance"] == "calibrated"

    after_comments = _comment_lines(target)
    assert len(after_comments) == 6, f"comments destroyed: {len(before_comments)} -> {len(after_comments)}"
    assert after_comments == before_comments

    after_doc = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert after_doc["routing_assumption"] == before_doc["routing_assumption"]
    assert after_doc["scope_tags"] == before_doc["scope_tags"]
    # The observed model list goes somewhere of its own instead of
    # overwriting the curated tags.
    assert after_doc["observed_models"] == ["model-x"]
    # The fit really did happen.
    assert after_doc["fitted"]["first_turn_input"] != before_doc["fitted"]["first_turn_input"]


def test_unfitted_prior_keys_are_carried_forward(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(52)

    prior = {
        "archetype": "carry_archetype",
        "scope_tags": ["curated-tag"],
        "sample_size": 0,
        "provenance": "seeded",
        "fitted": {
            "turns_per_run": {"dist": "negbinom", "r": 4, "p": 0.4},
            "hand_authored_extra": {"dist": "lognormal", "mu": 1.0, "sigma": 0.1},
        },
        "last_refit": "2020-01-01T00:00:00+00:00",
        "drift": False,
    }
    path = archetypes_dir / "carry_archetype.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(prior, f, sort_keys=False)

    _write_runs_csv(telemetry_dir, "big.csv", "carry_archetype", "model-x", rng, now, count=45)
    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["carry_archetype"]
    assert record["provenance"] == "calibrated"
    assert "hand_authored_extra" in record["carried_forward"]
    assert record["fitted"]["hand_authored_extra"] == prior["fitted"]["hand_authored_extra"]
    # A key that WAS refitted is not reported as carried forward.
    assert "turns_per_run" not in record["carried_forward"]

    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert written["fitted"]["hand_authored_extra"] == prior["fitted"]["hand_authored_extra"]
    assert written["scope_tags"] == ["curated-tag"]
    assert written["observed_models"] == ["model-x"]


def test_new_archetype_without_a_prior_gets_tags_from_observed_models(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(53)

    _write_runs_csv(telemetry_dir, "big.csv", "fresh_archetype", "model-x", rng, now, count=45)
    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)

    record = records["fresh_archetype"]
    assert record["scope_tags"] == ["model-x"]
    assert record["observed_models"] == ["model-x"]
    written = yaml.safe_load((archetypes_dir / "fresh_archetype.yaml").read_text(encoding="utf-8"))
    assert written["observed_models"] == ["model-x"]


# --- B4: never fit an unobservable feature --------------------------------
#
# retry_rate is identically 0 when the source cannot mark a retry, and
# reasoning_multiplier identically 1.0 when it cannot break out thinking.
# Fitting either produces a degenerate distribution whose CDF at the only
# observed value is 0 -- so the KS test returns D=1.0, p=0.0 and drift is
# flagged unconditionally, nightly, forever -- while stamping "this never
# happens" onto the archetype as a calibrated fact.


def _calibrate(tmp_path, name, rng, *, retries, reasoning, count=45, prior=None):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir(exist_ok=True)
    archetypes_dir.mkdir(exist_ok=True)
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    if prior is not None:
        with open(archetypes_dir / f"{name}.yaml", "w") as f:
            yaml.safe_dump(prior, f, sort_keys=False)
    _write_runs_csv(
        telemetry_dir, f"{name}.csv", name, "model-x", rng, now,
        count=count, retries=retries, reasoning=reasoning,
    )
    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)
    return records[name]


def test_unobservable_retry_rate_is_carried_forward_not_fitted(tmp_path):
    record = _calibrate(tmp_path, "no_retries", np.random.default_rng(61), retries=False, reasoning=False)

    assert record["provenance"] == "calibrated"
    assert "retry_rate" in record["carried_forward"]
    # The seeded prior survives untouched; nothing degenerate is written.
    assert record["fitted"]["retry_rate"] == DEFAULT_SEED_FITTED["retry_rate"]


def test_unobservable_reasoning_multiplier_is_carried_forward_not_fitted(tmp_path):
    record = _calibrate(tmp_path, "no_reasoning", np.random.default_rng(62), retries=True, reasoning=False)

    assert record["provenance"] == "calibrated"
    assert "reasoning_multiplier" in record["carried_forward"]
    spec = record["fitted"]["reasoning_multiplier"]
    # NOT the degenerate a=1e-3, b=999.999 that a flat 1.0 sample fits to.
    assert spec["a"] > 0.5, f"degenerate reasoning fit written as calibrated: {spec}"
    assert spec == refit_module.DEFAULT_SEED_FITTED["reasoning_multiplier"]


def test_observable_retry_rate_is_still_fitted(tmp_path):
    record = _calibrate(tmp_path, "with_retries", np.random.default_rng(63), retries=True, reasoning=False)

    assert "retry_rate" not in record["carried_forward"]
    assert record["fitted"]["retry_rate"] != DEFAULT_SEED_FITTED["retry_rate"]


def test_observable_reasoning_multiplier_is_still_fitted(tmp_path):
    record = _calibrate(tmp_path, "with_reasoning", np.random.default_rng(64), retries=True, reasoning=True)

    assert "reasoning_multiplier" not in record["carried_forward"]
    spec = record["fitted"]["reasoning_multiplier"]
    assert spec["dist"] == "beta_scaled"
    fitted_mean = spec["low"] + (spec["high"] - spec["low"]) * spec["a"] / (spec["a"] + spec["b"])
    # per_turn_reasoning = output * U(0.1, 0.8) -> true multiplier mean 1.45.
    assert fitted_mean == pytest.approx(1.45, rel=0.15)


def test_carried_forward_feature_is_excluded_from_the_drift_comparison():
    """Spec R13. A feature that was not fitted this cycle must not be able to
    flag drift: there is nothing for it to have drifted from.

    Built as a frame where the named feature is the ONLY thing that differs
    between the two windows, so the two calls differ in exactly one input.
    (Under the two-sample test of B5, a flat feature no longer flags on its
    own -- but naming it in `carried_forward` must still remove it from the
    comparison, which is what this pins down.)
    """
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(77)
    n_older, n_recent = 45, 25

    frame = _drift_frame(rng, n_older, n_recent, now)
    # Make retry_rate, and only retry_rate, unmistakably different recently.
    frame.loc[frame.index[n_older:], "retry_rate"] = rng.beta(17, 3, n_recent)

    assert refit_module._check_drift(frame, frozenset(), now) is True
    assert refit_module._check_drift(frame, frozenset({"retry_rate"}), now) is False


def test_unobservable_feature_is_reported_as_carried_forward(tmp_path):
    """The end-to-end path: a source that cannot mark retries produces a flat
    retry_rate, which must be named in `carried_forward` and therefore never
    drift-tested."""
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(3)

    _write_runs_csv(
        telemetry_dir, "history.csv", "flat_archetype", "model-x", rng, now,
        count=40, days_ago=70, retries=False, reasoning=False,
    )
    _write_runs_csv(
        telemetry_dir, "recent.csv", "flat_archetype", "model-x", rng, now,
        count=25, days_ago=2, retries=False, reasoning=False,
    )
    run_features = derive_run_features(load_telemetry(str(telemetry_dir)))
    assert not _feature_is_observable("retry_rate", run_features)
    assert not _feature_is_observable("reasoning_multiplier", run_features)

    record = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=False, now=now)["flat_archetype"]
    assert record["provenance"] == "calibrated"
    assert set(record["carried_forward"]) >= {"retry_rate", "reasoning_multiplier"}


def test_calibrated_record_never_writes_a_degenerate_conditional_fit(tmp_path):
    """The single most important invariant in the calibration loop: a field
    the source cannot observe is carried forward, never fitted to a degenerate
    constant and stamped `calibrated`."""
    record = _calibrate(tmp_path, "blind_source", np.random.default_rng(66), retries=False, reasoning=False)

    assert record["provenance"] == "calibrated"
    assert set(record["carried_forward"]) >= {"retry_rate", "reasoning_multiplier"}
    for feature in refit_module.CONDITIONAL_FEATURES:
        spec = record["fitted"][feature]
        assert spec == DEFAULT_SEED_FITTED[feature], f"{feature} was fitted from a data gap: {spec}"


# --- B5: the drift test's false-positive rate -----------------------------
#
# Spec N8. `_check_drift` ran a ONE-SAMPLE KS test against a CDF fitted from
# the comparison data. That is anti-conservative: the fitted distribution is
# not independent of the sample being tested, so the p-values are not uniform
# under the null and no multiplicity correction can rescue them.
# Benjamini-Hochberg measured 0.40 against a nominal 0.05.


def _drift_frame(rng, n_older, n_recent, now, shift_sigmas=0.0):
    """A run-features frame drawn from ONE stationary process, optionally
    with the recent window shifted by `shift_sigmas` standard deviations."""

    def draw(n, shift):
        return {
            "turns_per_run": rng.negative_binomial(20, 0.5, n).astype(float) + 5.0,
            "first_turn_input": rng.lognormal(8.5 + shift * 0.4, 0.4, n),
            "output_per_turn": rng.lognormal(6.0, 0.3, n),
            "cache_hit_rate": rng.beta(5, 3, n),
            "retry_rate": rng.beta(3, 17, n),
            "tool_result_size": rng.lognormal(6.5, 0.35, n),
            "reasoning_multiplier": 1.0 + 2.0 * rng.beta(2, 5, n),
        }

    older = draw(n_older, 0.0)
    recent = draw(n_recent, shift_sigmas)
    frame = pd.DataFrame({k: np.concatenate([older[k], recent[k]]) for k in older})
    frame["timestamp"] = [now - pd.Timedelta(days=70)] * n_older + [now - pd.Timedelta(days=2)] * n_recent
    return frame


def test_drift_false_positive_rate_is_near_nominal():
    """40 datasets, every one drawn from a single stationary process. A single
    `assert drift is False` is flaky by construction, so this asserts a RATE."""
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    flags = 0
    for seed in range(40):
        frame = _drift_frame(np.random.default_rng(1000 + seed), 45, 25, now)
        if refit_module._check_drift(frame, frozenset(), now):
            flags += 1

    rate = flags / 40
    assert rate < 0.15, f"drift false-positive rate {rate:.3f} on stationary data (nominal 0.05)"


def test_drift_still_detects_a_two_sigma_shift():
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    detected = 0
    seeds = range(2000, 2012)
    for seed in seeds:
        frame = _drift_frame(np.random.default_rng(seed), 45, 25, now, shift_sigmas=2.0)
        if refit_module._check_drift(frame, frozenset(), now):
            detected += 1

    power = detected / len(list(seeds))
    assert power >= 0.9, f"only {power:.2f} power against a 2-sigma shift"


def test_drift_needs_enough_samples_on_both_sides():
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    assert refit_module.DRIFT_MIN_SAMPLE_PER_SIDE == 20

    # A big shift that would certainly be detected at full sample size.
    too_few_recent = _drift_frame(np.random.default_rng(7), 45, 8, now, shift_sigmas=4.0)
    assert refit_module._check_drift(too_few_recent, frozenset(), now) is False

    too_few_older = _drift_frame(np.random.default_rng(8), 8, 45, now, shift_sigmas=4.0)
    assert refit_module._check_drift(too_few_older, frozenset(), now) is False

    enough = _drift_frame(np.random.default_rng(9), 45, 25, now, shift_sigmas=4.0)
    assert refit_module._check_drift(enough, frozenset(), now) is True


# --- B6: map project tags to archetypes (decision D-C) --------------------
#
# Spec R3. Real telemetry's `archetype` column holds PROJECT names, taken from
# the gateway's `[TRACE_META] project=` marker. Grouping on it wrote
# `archetypes/billing.yaml` and never calibrated a shipped archetype, while
# rows with no tag at all were silently dropped by .dropna() and the nightly
# Action reported changed=false while doing nothing.


def _write_map(tmp_path, mapping, name="archetype_map.yaml"):
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"version": 1, "projects": dict(mapping)}, f, sort_keys=False)
    return str(path)


def test_mapped_project_tag_calibrates_the_mapped_archetype(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(81)

    shutil.copyfile(
        os.path.join(REPO_ROOT, "archetypes", "agentic_coding_medium_repo.yaml"),
        archetypes_dir / "agentic_coding_medium_repo.yaml",
    )
    map_path = _write_map(tmp_path, {"billing": "agentic_coding_medium_repo"})
    _write_runs_csv(telemetry_dir, "t.csv", "billing", "model-x", rng, now, count=45)

    result = run_refit(
        str(telemetry_dir), str(archetypes_dir), dry_run=False, now=now,
        archetype_map_path=map_path,
    )

    assert set(result["records"]) == {"agentic_coding_medium_repo"}
    assert result["records"]["agentic_coding_medium_repo"]["provenance"] == "calibrated"
    assert result["unmapped"] == {}
    assert result["untagged_runs"] == 0
    assert not (archetypes_dir / "billing.yaml").exists()


def test_unmapped_tag_is_reported_loudly_and_writes_no_file(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(82)

    _write_runs_csv(telemetry_dir, "t.csv", "some_unknown_project", "model-x", rng, now, count=12)

    result = run_refit(
        str(telemetry_dir), str(archetypes_dir), dry_run=False, now=now,
        archetype_map_path=_write_map(tmp_path, {}),
    )

    assert result["records"] == {}
    assert result["unmapped"] == {"some_unknown_project": 12}
    assert list(archetypes_dir.iterdir()) == []


def test_untagged_runs_are_counted_not_silently_dropped(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(83)

    _write_runs_csv(telemetry_dir, "tagged.csv", "billing", "model-x", rng, now, count=31)
    _write_runs_csv(telemetry_dir, "untagged.csv", None, "model-x", rng, now, count=7)

    result = run_refit(
        str(telemetry_dir), str(archetypes_dir), dry_run=False, now=now,
        archetype_map_path=_write_map(tmp_path, {"billing": "chat_qa_light"}),
    )

    assert result["untagged_runs"] == 7
    assert set(result["records"]) == {"chat_qa_light"}


def test_a_tag_naming_an_existing_archetype_maps_to_itself(tmp_path):
    """An explicit map entry is only needed for a genuine project tag."""
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(84)

    shutil.copyfile(
        os.path.join(REPO_ROOT, "archetypes", "chat_qa_light.yaml"),
        archetypes_dir / "chat_qa_light.yaml",
    )
    _write_runs_csv(telemetry_dir, "t.csv", "chat_qa_light", "model-x", rng, now, count=40)

    result = run_refit(
        str(telemetry_dir), str(archetypes_dir), dry_run=False, now=now,
        archetype_map_path=_write_map(tmp_path, {}),
    )

    assert set(result["records"]) == {"chat_qa_light"}
    assert result["unmapped"] == {}


def test_load_archetype_map_returns_empty_for_a_missing_file(tmp_path):
    assert refit_module.load_archetype_map(str(tmp_path / "nope.yaml")) == {}


def test_main_warns_about_unmapped_tags_but_exits_zero(tmp_path, capsys):
    """The nightly GitHub Action must not fail on day one just because some
    project has no map entry yet."""
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    rng = np.random.default_rng(85)
    now = pd.Timestamp.now(tz="UTC")

    shutil.copyfile(
        os.path.join(REPO_ROOT, "archetypes", "chat_qa_light.yaml"),
        archetypes_dir / "chat_qa_light.yaml",
    )
    _write_runs_csv(telemetry_dir, "ok.csv", "chat_qa_light", "model-x", rng, now, count=35)
    _write_runs_csv(telemetry_dir, "bad.csv", "mystery_project", "model-x", rng, now, count=9)

    exit_code = refit_module.main([
        "--telemetry-dir", str(telemetry_dir),
        "--archetypes-dir", str(archetypes_dir),
        "--archetype-map", _write_map(tmp_path, {}),
    ])

    assert exit_code == 0
    output = capsys.readouterr()
    combined = output.out + output.err
    assert "mystery_project" in combined
    assert "9" in combined


def test_main_exits_nonzero_when_runs_exist_but_nothing_was_written(tmp_path, capsys):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    rng = np.random.default_rng(86)
    now = pd.Timestamp.now(tz="UTC")

    _write_runs_csv(telemetry_dir, "bad.csv", "mystery_project", "model-x", rng, now, count=20)

    exit_code = refit_module.main([
        "--telemetry-dir", str(telemetry_dir),
        "--archetypes-dir", str(archetypes_dir),
        "--archetype-map", _write_map(tmp_path, {}),
    ])

    assert exit_code != 0
    combined = "".join(capsys.readouterr())
    assert "mystery_project" in combined


def test_main_exits_zero_when_there_is_no_telemetry_at_all(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()

    exit_code = refit_module.main([
        "--telemetry-dir", str(telemetry_dir),
        "--archetypes-dir", str(archetypes_dir),
        "--archetype-map", _write_map(tmp_path, {}),
    ])

    assert exit_code == 0


def test_shipped_archetype_map_is_loadable_and_targets_real_archetypes():
    mapping = refit_module.load_archetype_map(os.path.join(REPO_ROOT, "archetype_map.yaml"))
    for project, archetype in mapping.items():
        assert isinstance(project, str) and isinstance(archetype, str)
        assert os.path.exists(os.path.join(REPO_ROOT, "archetypes", f"{archetype}.yaml")), (
            f"archetype_map.yaml points {project!r} at a nonexistent archetype {archetype!r}"
        )


# --- B7: bound telemetry growth, make ingestion idempotent ----------------
#
# Spec F6 + duplicate ingestion. The harvester commits one CSV per source per
# night forever and load_telemetry read every one of them before filtering to
# 90 days. And a re-run or an overlapping harvest window duplicates rows,
# which inflates turns_per_run for every affected run.


def _dated_csv(telemetry_dir, filename, tag, rng, now, count, days_ago=0.0):
    _write_runs_csv(telemetry_dir, filename, tag, "model-x", rng, now, count=count, days_ago=days_ago)


def test_load_telemetry_skips_files_dated_outside_the_window(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    now = pd.Timestamp("2026-06-01T00:00:00Z")
    rng = np.random.default_rng(91)

    _dated_csv(telemetry_dir, "appinsights_20260530.csv", "fresh", rng, now, 2)
    _dated_csv(telemetry_dir, "appinsights_20250101.csv", "stale", rng, now, 2, days_ago=500)
    _dated_csv(telemetry_dir, "claude_code_2026-05-20.csv", "dashed", rng, now, 2)

    df = load_telemetry(str(telemetry_dir), now=now)

    assert set(df["archetype"]) == {"fresh", "dashed"}


def test_load_telemetry_still_reads_an_undated_filename(tmp_path):
    """A hand-dropped export has no date in its name; refusing to read it
    would silently ignore data an operator deliberately placed."""
    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    now = pd.Timestamp("2026-06-01T00:00:00Z")
    rng = np.random.default_rng(92)

    _dated_csv(telemetry_dir, "manual_export.csv", "handmade", rng, now, 2)

    df = load_telemetry(str(telemetry_dir), now=now)
    assert set(df["archetype"]) == {"handmade"}


def test_the_same_csv_ingested_twice_yields_identical_run_features(tmp_path):
    """A harvester re-run, or two overlapping harvest windows, must not
    inflate turns_per_run."""
    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    now = pd.Timestamp("2026-06-01T00:00:00Z")
    rng = np.random.default_rng(93)

    _dated_csv(telemetry_dir, "appinsights_20260531.csv", "demo", rng, now, 6)
    once = derive_run_features(load_telemetry(str(telemetry_dir), now=now))

    shutil.copyfile(
        telemetry_dir / "appinsights_20260531.csv",
        telemetry_dir / "appinsights_20260601.csv",
    )
    twice = derive_run_features(load_telemetry(str(telemetry_dir), now=now))

    assert len(twice) == len(once)
    pd.testing.assert_frame_equal(
        once.sort_values("run_id").reset_index(drop=True),
        twice.sort_values("run_id").reset_index(drop=True),
    )


def test_duplicate_rows_do_not_inflate_turns_per_run(tmp_path):
    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    now = pd.Timestamp("2026-06-01T00:00:00Z")

    rows = _build_run_rows(
        run_id="run-dup",
        archetype="demo",
        model_id="model-x",
        timestamp=now - pd.Timedelta(days=1),
        turns=3,
        first_input=1000.0,
        per_turn_output=200.0,
        tool_result=150.0,
        cache_hit_rate=0.4,
    )
    frame = pd.DataFrame(rows + rows)[BASE_COLUMNS]
    frame.to_csv(telemetry_dir / "appinsights_20260531.csv", index=False)

    features = derive_run_features(load_telemetry(str(telemetry_dir), now=now))

    assert len(features) == 1
    assert features.iloc[0]["turns_per_run"] == 3


# --- --dry-run must survive an archetype that already has a file on disk ---


def test_dry_run_prints_a_record_merged_from_an_existing_yaml_prior(tmp_path, capsys):
    """`refit.py --dry-run` on the NORMAL case: a prior already on disk.

    `_load_existing_doc` reads with ruamel in round-trip mode, so every float
    in the prior arrives as `ruamel.yaml.scalarfloat.ScalarFloat` and every
    string as a ruamel `ScalarString`. `_plain` deep-converted ruamel
    CONTAINERS but returned scalars untouched, so those subclasses leaked into
    the record -- and the dry-run path's `yaml.safe_dump` dispatches on the
    EXACT type, falling through to `represent_undefined`:

        yaml.representer.RepresenterError: ('cannot represent an object', 1.0)

    Every shipped archetype carries `reasoning_multiplier.low: 1.0`, and the
    Anthropic feed can never observe reasoning, so that value is carried
    forward on the very first real refit. That makes `--dry-run` -- the
    command an operator runs to preview a calibration before trusting it --
    the first command to crash. The existing dry-run test missed it because it
    runs against an EMPTY archetypes dir, where the fallback prior is made of
    plain Python floats.
    """
    telemetry_dir = tmp_path / "telemetry"
    archetypes_dir = tmp_path / "archetypes"
    telemetry_dir.mkdir()
    archetypes_dir.mkdir()
    now = pd.Timestamp("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(909)

    prior = {
        "archetype": "prior_archetype",
        "scope_tags": ["agentic", "coding"],
        "provenance": "seeded",
        "fitted": {
            "reasoning_multiplier": {
                "dist": "beta_scaled", "a": 2, "b": 5, "low": 1.0, "high": 3.0,
            },
        },
    }
    with open(archetypes_dir / "prior_archetype.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(prior, f, sort_keys=False)

    # reasoning=False: the feed cannot observe reasoning, so the band above is
    # carried forward rather than refitted.
    _write_runs_csv(
        telemetry_dir, "large.csv", "prior_archetype", "model-x", rng, now,
        count=40, reasoning=False,
    )

    records = _refit_records(tmp_path, telemetry_dir, archetypes_dir, dry_run=True, now=now)

    record = records["prior_archetype"]
    assert "reasoning_multiplier" in record["carried_forward"]
    # Plain Python types, not ruamel subclasses -- this is what safe_dump and
    # every JSON consumer of the record actually require.
    band = record["fitted"]["reasoning_multiplier"]
    assert type(band["low"]) is float
    assert type(band["high"]) is float
    assert type(band["dist"]) is str
    assert all(type(tag) is str for tag in record["scope_tags"])

    captured = capsys.readouterr()
    assert "prior_archetype" in captured.out
    assert "reasoning_multiplier" in captured.out


def test_load_telemetry_accepts_mixed_iso8601_precision(tmp_path):
    """Application Insights emits both whole-second and nanosecond timestamps.

    ``pd.to_datetime`` with no ``format`` infers one from the first row, so a
    single CSV carrying both precisions raises ValueError and takes the whole
    nightly refit down. This is the ordinary shape of the primary production
    feed, not an edge case.
    """
    rows = []
    for turn, stamp in enumerate(
        ["2026-08-20T09:29:47+00:00", "2026-08-20T09:29:47.050359713+00:00"]
    ):
        rows.append({
            "run_id": "r1", "parent_run_id": None, "archetype": "a", "model_id": "m",
            "turn_index": turn, "retry_of": None, "input_uncached": 100.0,
            "cache_write": 0.0, "cache_read": 0.0, "output": 10.0, "reasoning": None,
            "tool_calls_count": 0, "timestamp": stamp,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "appinsights_20260820.csv", index=False)

    df = load_telemetry(str(tmp_path), now=pd.Timestamp("2026-08-23", tz="UTC"))

    assert len(df) == 2
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert df["timestamp"].is_monotonic_increasing
