"""The end-to-end proof: vendor logs in, schema-valid estimate report out.

Every other test in this suite exercises one seam. This one runs the whole
loop the way production will run it, on data shaped the way production data is
actually shaped -- which is the only way the shape-level defects this project
was built to fix stay fixed:

* **The telemetry tag is a PROJECT name, not an archetype name.** The gateway
  sets `archetype` from the `[TRACE_META] project=` marker, so real rows say
  `billing`, never `agentic_coding_medium_repo`. A fixture that tags rows with
  the archetype name directly would pass while `archetype_map.yaml` did
  nothing at all, which is exactly the disjoint-namespace defect (spec R3).
  ``test_unmapped_project_calibrates_nothing`` is the control: drop the map
  entry and the same telemetry calibrates NOTHING.
* **`retry_of` is null for every row** the Anthropic feed produces, so
  `retry_rate` must land in `carried_forward` rather than being fitted to a
  degenerate spike at zero.
* **`reasoning` is null for every row** too -- Anthropic does not break
  thinking out of `output_tokens` -- so `reasoning_multiplier` must ALSO be
  carried forward with the seeded prior intact (decision D-B).
* **`turns_per_run` is generated overdispersed** (negative binomial, the
  process refit.py assumes). Underdispersed counts make `fit_negbinom` take
  its `variance = mean * 1.2` fallback silently, and the "calibrated" fit
  would then be the fallback rather than a fit.
* **The data comes from ONE stationary process**, so `drift` must be False.
  The seed is pinned: with `ks_2samp` plus Benjamini-Hochberg the measured
  false-positive rate is ~0.04, low enough for a single pinned dataset.
* **Volume aggregation is a sum of independent runs** (decision D-A), so the
  per-run P80/P50 must be materially WIDER than the period-level ratio. If a
  period were still one run scaled by N, the two ratios would be identical.

Nothing here touches the repository's real `telemetry/` or `archetypes/`
directories: the archetype library is copied into a tmp dir first, so the
refit merges onto the real seeded priors without rewriting them.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from jsonschema import Draft202012Validator

from engine.cli import main as cli_main
from refit.refit import (
    _recency_weights,
    derive_run_features,
    load_telemetry,
    run_refit,
)
from telemetry.normalize import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "estimate_report.schema.json"

# The telemetry tag is the PROJECT, and the archetype it maps onto. Keeping
# them visibly different is the entire point of the fixture.
PROJECT_TAG = "billing"
ARCHETYPE = "agentic_coding_medium_repo"
MODEL_ID = "claude-sonnet-4"

# Fixed so the whole proof is reproducible, including the drift verdict.
NOW = pd.Timestamp("2026-08-23T00:00:00+00:00")
SEED = 20260823
N_RUNS = 140

TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)


# --------------------------------------------------------------------------
# Synthetic vendor-native telemetry
# --------------------------------------------------------------------------


def _claude_code_records(rng: np.random.Generator) -> list[dict]:
    """One Claude Code / Anthropic-style usage record per API call.

    The context-accumulation shape is the real one: turn t's input is turn
    t-1's input plus turn t-1's output plus whatever new tool output was
    injected, which is what makes refit.py's marginal `tool_result_size`
    estimator meaningful. `retry_of_message_id` and any thinking-token field
    are absent on every record, because the Anthropic Messages API emits
    neither.
    """
    records: list[dict] = []
    for i in range(N_RUNS):
        # 1..85 days old, evenly spread. Stationary: nothing about the
        # generating distribution depends on `i`.
        age_days = 1.0 + (i * 84.0) / (N_RUNS - 1)
        # Floored to whole seconds so every row in the CSV serializes with
        # ONE ISO-8601 format. `load_telemetry` calls `pd.to_datetime` with
        # no explicit `format`, and pandas infers a single format from the
        # first element -- a column mixing "...:47+00:00" with
        # "...:47.050359713+00:00" raises rather than parsing.
        started = (NOW - pd.Timedelta(days=age_days)).floor("s")

        # OVERDISPERSED on purpose (var 15 vs mean 7). rng.integers here
        # would hand fit_negbinom a sample it silently replaces.
        turns = int(rng.negative_binomial(4, 0.4)) + 1

        total_input = int(round(rng.lognormal(math.log(4000.0), 0.45)))
        prev_input = 0
        prev_output = 0
        for turn_index in range(turns):
            if turn_index == 0:
                cache_write = int(round(0.9 * total_input))
                cache_read = 0
                uncached = total_input - cache_write
            else:
                prior = prev_input + prev_output
                cache_read = int(round(0.85 * prior))
                uncached = prior - cache_read
                # New tool output injected into the context this turn. This
                # is the quantity refit.py recovers as tool_result_size.
                cache_write = max(int(round(rng.lognormal(math.log(900.0), 0.6))), 1)
                total_input = prior + cache_write

            output = max(int(round(rng.lognormal(math.log(700.0), 0.5))), 1)

            records.append(
                {
                    "session_id": f"run-{i:04d}",
                    "message_id": f"msg-{i:04d}-{turn_index}",
                    # Absent, not 0: the Anthropic feed cannot mark a retry.
                    "retry_of_message_id": None,
                    "model": MODEL_ID,
                    "turn_index": turn_index,
                    # A PROJECT name, from the [TRACE_META] project= marker.
                    "workflow_tag": PROJECT_TAG,
                    "tool_use_count": 1 if turn_index else 0,
                    "usage": {
                        "input_tokens": uncached,
                        "cache_creation_input_tokens": cache_write,
                        "cache_read_input_tokens": cache_read,
                        "output_tokens": output,
                        # No thinking-token field exists. reasoning stays null.
                    },
                    "created_at": (started + pd.Timedelta(minutes=turn_index)).isoformat(),
                }
            )
            prev_input, prev_output = total_input, output
    return records


def _write_map(path: Path, projects: dict[str, str]) -> Path:
    path.write_text(yaml.safe_dump({"version": 1, "projects": projects}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def harvest(tmp_path_factory):
    """Vendor JSONL -> normalize.py -> a standard telemetry CSV on disk."""
    root = tmp_path_factory.mktemp("e2e")
    raw = root / "claude_code_raw.jsonl"
    rng = np.random.default_rng(SEED)
    with raw.open("w", encoding="utf-8") as fh:
        for record in _claude_code_records(rng):
            fh.write(json.dumps(record) + "\n")

    telemetry_dir = root / "telemetry"
    telemetry_dir.mkdir()
    frame = normalize("claude-code", str(raw))
    csv_path = telemetry_dir / "claude_code_2026-08-23.csv"
    frame.to_csv(csv_path, index=False)

    return {"root": root, "telemetry_dir": telemetry_dir, "csv": csv_path, "frame": frame}


@pytest.fixture(scope="module")
def calibrated(harvest, tmp_path_factory):
    """The nightly refit, run over that CSV with a real project->archetype map."""
    root = harvest["root"]
    archetypes_dir = root / "archetypes"
    shutil.copytree(REPO_ROOT / "archetypes", archetypes_dir)
    map_path = _write_map(root / "archetype_map.yaml", {PROJECT_TAG: ARCHETYPE})

    result = run_refit(
        telemetry_dir=str(harvest["telemetry_dir"]),
        archetypes_dir=str(archetypes_dir),
        now=NOW,
        archetype_map_path=str(map_path),
    )
    return {"result": result, "archetypes_dir": archetypes_dir}


@pytest.fixture(scope="module")
def validator():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


# --------------------------------------------------------------------------
# The telemetry the vendor actually emits
# --------------------------------------------------------------------------


def test_normalized_feed_has_no_retry_and_no_reasoning(harvest):
    """The two columns the Anthropic feed structurally cannot fill are null.

    Not "mostly null" -- null on every single row. Everything the rest of
    this file asserts about `carried_forward` depends on it.
    """
    frame = harvest["frame"]
    assert len(frame) > 0
    assert frame["retry_of"].isna().all()
    assert frame["reasoning"].isna().all()
    # And the tag really is the project, not the archetype.
    assert set(frame["archetype"].unique()) == {PROJECT_TAG}
    assert ARCHETYPE not in set(frame["archetype"].unique())


def test_same_csv_ingested_twice_yields_identical_run_features(harvest, tmp_path):
    """A re-harvested overlapping window must not inflate turns_per_run.

    The harvester commits one file per run, so an operator who re-triggers it
    lands the same rows under a second filename. `load_telemetry` de-dupes on
    (run_id, turn_index, retry_of, timestamp), and the proof is that the
    derived run features are byte-identical to the single-file case (spec F6).
    """
    once = derive_run_features(load_telemetry(str(harvest["telemetry_dir"]), now=NOW))

    doubled = tmp_path / "telemetry"
    doubled.mkdir()
    shutil.copy(harvest["csv"], doubled / "claude_code_2026-08-23.csv")
    shutil.copy(harvest["csv"], doubled / "claude_code_2026-08-24.csv")
    twice = derive_run_features(load_telemetry(str(doubled), now=NOW))

    assert len(twice) == len(once)
    pd.testing.assert_frame_equal(once, twice)


# --------------------------------------------------------------------------
# The refit
# --------------------------------------------------------------------------


def test_project_tag_resolves_to_the_mapped_archetype(calibrated):
    """`billing` calibrates `agentic_coding_medium_repo`, and nothing is lost."""
    result = calibrated["result"]
    assert sorted(result["records"]) == [ARCHETYPE]
    assert result["unmapped"] == {}
    assert result["untagged_runs"] == 0
    # No `archetypes/billing.yaml` was created -- the pre-D-C failure mode.
    assert not (calibrated["archetypes_dir"] / f"{PROJECT_TAG}.yaml").exists()

    record = result["records"][ARCHETYPE]
    assert record["provenance"] == "calibrated"
    assert record["sample_size"] == N_RUNS
    assert record["observed_models"] == [MODEL_ID]


def test_unmapped_project_calibrates_nothing(harvest, tmp_path):
    """The control. Without its map entry the SAME telemetry fits nothing.

    This is what makes the project-name tagging above load-bearing rather
    than decorative: `billing` names no file in `archetypes/`, so with an
    empty map it is reported by name with its run count and dropped.
    """
    archetypes_dir = tmp_path / "archetypes"
    shutil.copytree(REPO_ROOT / "archetypes", archetypes_dir)
    map_path = _write_map(tmp_path / "empty_map.yaml", {})

    result = run_refit(
        telemetry_dir=str(harvest["telemetry_dir"]),
        archetypes_dir=str(archetypes_dir),
        now=NOW,
        archetype_map_path=str(map_path),
    )

    assert result["records"] == {}
    assert result["unmapped"] == {PROJECT_TAG: N_RUNS}
    assert not (archetypes_dir / f"{PROJECT_TAG}.yaml").exists()


def test_unobservable_features_are_carried_forward_not_fitted(calibrated):
    """`retry_rate` and `reasoning_multiplier` keep their seeded priors.

    Both are identically degenerate in this feed (retry_rate 0.0 for every
    run, reasoning_multiplier 1.0 for every run). Fitting either would stamp
    a data gap `calibrated`; the record must instead name them in
    `carried_forward` and leave the prior byte-identical to the shipped one.
    """
    record = calibrated["result"]["records"][ARCHETYPE]
    seeded = yaml.safe_load((REPO_ROOT / "archetypes" / f"{ARCHETYPE}.yaml").read_text("utf-8"))

    assert "retry_rate" in record["carried_forward"]
    assert "reasoning_multiplier" in record["carried_forward"]
    assert record["fitted"]["retry_rate"] == seeded["fitted"]["retry_rate"]
    assert record["fitted"]["reasoning_multiplier"] == seeded["fitted"]["reasoning_multiplier"]
    # The reasoning prior is a band, and the band survived intact -- a fit
    # from this feed would have collapsed it onto the single value 1.0.
    assert record["fitted"]["reasoning_multiplier"]["low"] == 1.0
    assert record["fitted"]["reasoning_multiplier"]["high"] == 3.0

    # Everything the feed CAN observe was genuinely refitted, so this is not
    # a "nothing was fitted" pass.
    for feature in ("turns_per_run", "first_turn_input", "output_per_turn",
                    "cache_hit_rate", "tool_result_size"):
        assert feature not in record["carried_forward"]
        assert record["fitted"][feature] != seeded["fitted"][feature]


def test_hand_authored_archetype_knowledge_survives_calibration(calibrated):
    """scope_tags and routing_assumption are curated, not fit output (F2)."""
    record = calibrated["result"]["records"][ARCHETYPE]
    seeded = yaml.safe_load((REPO_ROOT / "archetypes" / f"{ARCHETYPE}.yaml").read_text("utf-8"))

    assert record["scope_tags"] == seeded["scope_tags"]
    # Specifically NOT replaced by the bare observed model list.
    assert record["scope_tags"] != record["observed_models"]

    written = yaml.safe_load(
        (calibrated["archetypes_dir"] / f"{ARCHETYPE}.yaml").read_text("utf-8")
    )
    assert written["routing_assumption"] == seeded["routing_assumption"]
    assert written["provenance"] == "calibrated"


def test_turns_per_run_is_a_real_negbinom_fit_not_the_degenerate_fallback(
    calibrated, harvest
):
    """The calibrated count fit reproduces the sample's own moments.

    `fit_negbinom` replaces the variance with `mean * 1.2` whenever the
    sample is underdispersed, which yields a plausible-looking spec that is
    not a fit of anything. Asserting the fitted (r, p) reproduce the WEIGHTED
    sample mean and variance is what distinguishes the two.
    """
    features = derive_run_features(load_telemetry(str(harvest["telemetry_dir"]), now=NOW))
    values = features["turns_per_run"].to_numpy(dtype=float)
    weights = _recency_weights(features["timestamp"], NOW)
    weight_sum = weights.sum()
    mean = float(np.sum(weights * values) / weight_sum)
    variance = float(np.sum(weights * (values - mean) ** 2) / weight_sum)

    # Overdispersed, so the fallback branch is never reached.
    assert variance > mean, f"sample is not overdispersed: var={variance} mean={mean}"

    spec = calibrated["result"]["records"][ARCHETYPE]["fitted"]["turns_per_run"]
    assert spec["dist"] == "negbinom"
    r, p = spec["r"], spec["p"]
    assert r == pytest.approx(mean**2 / (variance - mean), rel=1e-9)
    # A negbinom's own moments must come back out as the sample's.
    assert r * (1 - p) / p == pytest.approx(mean, rel=1e-9)
    assert r * (1 - p) / p**2 == pytest.approx(variance, rel=1e-9)
    # And the fallback's variance would have been mean * 1.2; it was not.
    assert variance == pytest.approx(
        r * (1 - p) / p**2, rel=1e-9
    ) and variance != pytest.approx(mean * 1.2, rel=1e-9)


def test_one_stationary_process_does_not_flag_drift(calibrated):
    """Nothing changed between the older and recent windows, so nothing drifted.

    Both windows are drawn from one generator with no time dependence, and
    both sides clear DRIFT_MIN_SAMPLE_PER_SIDE. A True here means the drift
    test is firing on stationary data (spec R12/R16/N8).
    """
    record = calibrated["result"]["records"][ARCHETYPE]
    assert record["drift"] is False


# --------------------------------------------------------------------------
# The estimate
# --------------------------------------------------------------------------


def _run_cli(calibrated, out_path, *extra):
    argv = [
        "--task", f"{calibrated['archetypes_dir'] / (ARCHETYPE + '.yaml')}={MODEL_ID}",
        "--model-profiles", str(REPO_ROOT / "model_profiles"),
        "--org-id", "acme",
        "--runs-per-day", "6",
        "--active-users", "4",
        "--working-days", "20",
        "--trials", "4000",
        "--seed", "42",
        "--generated-at", "2026-08-23T00:00:00+00:00",
        "--estimate-id", "e2e",
        "--out", str(out_path),
        *extra,
    ]
    assert cli_main(argv) == 0
    return json.loads(out_path.read_text("utf-8"))


@pytest.fixture(scope="module")
def report(calibrated, tmp_path_factory):
    out = tmp_path_factory.mktemp("report") / "report.json"
    return _run_cli(calibrated, out)


def test_report_from_calibrated_archetype_validates(report, validator):
    """The document that leaves the engine satisfies the published contract."""
    errors = sorted(validator.iter_errors(report), key=lambda e: e.path)
    assert errors == [], [f"{list(e.path)}: {e.message}" for e in errors]


def test_report_carries_the_calibration_provenance_through(report):
    """The estimate says, in its own envelope, what it rests on."""
    entries = {entry["archetype"]: entry for entry in report["provenance"]["archetypes"]}
    entry = entries[ARCHETYPE]
    assert entry["provenance"] == "calibrated"
    assert entry["sample_size"] == N_RUNS
    assert entry["drift"] is False
    assert "retry_rate" in entry["carried_forward"]
    assert "reasoning_multiplier" in entry["carried_forward"]
    assert report["provenance"]["calibrated_share"] == pytest.approx(1.0)
    assert report["provenance"]["seeded_share"] == pytest.approx(0.0)


def test_per_run_spread_is_materially_wider_than_the_period_spread(report):
    """The headline guarantee of the volume fix (decision D-A).

    A period total is the SUM of 480 independent runs, so per-run noise
    averages out and the period P80/P50 collapses toward 1. Before the fix a
    period was ONE run scaled by 480, which leaves relative dispersion
    unchanged -- the two ratios below would then be equal to within Monte
    Carlo noise, which is what this test exists to prevent regressing to.
    """
    period = report["rollup"]["by_model"][MODEL_ID]["percentiles"]
    per_run = report["per_run"]["by_model"][MODEL_ID]["percentiles"]

    for token_class in TOKEN_CLASSES:
        period_ratio = period[token_class]["p80"] / period[token_class]["p50"]
        run_ratio = per_run[token_class]["p80"] / per_run[token_class]["p50"]

        # The quantity that actually collapses is the EXCESS over the median.
        # Summing N iid runs shrinks relative dispersion by ~sqrt(N); at
        # N = 6 * 4 * 20 = 480 that is ~22x, and measured here it is 24-30x.
        # Comparing the raw ratios instead would be a much weaker claim,
        # because a ratio near 1 makes any multiple of it look large.
        excess_run = run_ratio - 1.0
        excess_period = period_ratio - 1.0
        assert run_ratio > 1.4, (token_class, run_ratio)
        assert period_ratio < 1.10, (token_class, period_ratio)
        assert excess_run > 10.0 * excess_period, (token_class, excess_run, excess_period)

    # Only the SPREAD collapsed: the level still scales with the run count.
    # Not exactly 480x, because the period p50 tracks 480 * the per-run MEAN
    # while the denominator is the per-run MEDIAN, and these distributions
    # are right-skewed enough for mean/median to sit near 1.4.
    level = period["output"]["p50"] / per_run["output"]["p50"]
    assert 400 < level < 900, level


def test_report_names_no_currency_anywhere(report):
    """The no-dollars invariant, checked against the serialized document."""
    text = json.dumps(report).lower()
    for forbidden in ("usd", "cost_", "_cost", "dollar", "price", "$"):
        assert forbidden not in text, forbidden


# --------------------------------------------------------------------------
# The entry point, out of process
# --------------------------------------------------------------------------


def test_cli_runs_as_a_subprocess_and_is_deterministic_across_processes(
    calibrated, tmp_path, validator
):
    """`python -m engine.cli` is a real entry point, and its seed is honoured
    across process boundaries.

    Determinism has to be CROSS-PROCESS: anything keyed on `id()` or on a
    str hash reproduces perfectly within one interpreter and diverges between
    two (spec N1/N2). Two subprocesses, same seed, byte-identical output.
    """
    argv = [
        sys.executable, "-m", "engine.cli",
        "--task", f"{calibrated['archetypes_dir'] / (ARCHETYPE + '.yaml')}={MODEL_ID}",
        "--model-profiles", str(REPO_ROOT / "model_profiles"),
        "--runs-per-day", "6",
        "--active-users", "4",
        "--working-days", "20",
        "--trials", "500",
        "--seed", "42",
        "--generated-at", "2026-08-23T00:00:00+00:00",
    ]
    first = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    second = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr

    assert first.stdout == second.stdout
    payload = json.loads(first.stdout)
    assert sorted(validator.iter_errors(payload), key=lambda e: e.path) == []
    assert payload["trials"] == 500
    assert payload["seed"] == 42
