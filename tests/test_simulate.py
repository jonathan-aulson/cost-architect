"""Tests for engine.simulate covering the Monte Carlo engine's contract:
superlinear context growth, cache mechanics, percentile ordering, and
determinism under a fixed seed.
"""

import json

import numpy as np

from engine.simulate import TOKEN_CLASSES, _simulate_task_runs, simulate


def _constant(value):
    return {"dist": "constant", "value": value}


_HUGE_WINDOW_PROFILE = {
    "context_window": 10**9,
    "long_context_threshold": 10**9,
    "reasoning_configured": False,
    "cache_write_ratio": 0.3,
}


def _total_input(run_result):
    """Sum the three input token classes across all trials into one array."""
    return run_result["input_uncached"] + run_result["input_cache_write"] + run_result["input_cache_read"]


def _make_task(turns, cache_hit_rate=0.0):
    return {
        "task_id": "t",
        "presumed_model": "gpt-4o",
        "system_tokens": 1000,
        "tools_tokens": 500,
        "tool_result_size": _constant(0),
        "turns_per_run": _constant(turns),
        "cache_hit_rate": _constant(cache_hit_rate),
        "output_per_turn": _constant(800),
        "retry_rate": _constant(0.0),
    }


def test_context_accumulation_is_superlinear():
    """Total input tokens for a 10-turn run must exceed 10x the first-turn
    input, because accumulated_history compounds each turn rather than the
    loop behaving like avg_input * turns.
    """
    trials = 1
    rng_one_turn = np.random.default_rng(1)
    rng_ten_turns = np.random.default_rng(1)

    one_turn_result = _simulate_task_runs(
        _make_task(turns=1), _HUGE_WINDOW_PROFILE, {}, trials, rng_one_turn, fixed_factors=None
    )
    ten_turn_result = _simulate_task_runs(
        _make_task(turns=10), _HUGE_WINDOW_PROFILE, {}, trials, rng_ten_turns, fixed_factors=None
    )

    first_turn_input = _total_input(one_turn_result)[0]
    ten_turn_total_input = _total_input(ten_turn_result)[0]

    assert first_turn_input > 0
    assert ten_turn_total_input > 10 * first_turn_input


def test_higher_cache_hit_rate_lowers_uncached_tokens():
    """A higher cache_hit_rate should shift more input tokens into
    input_cache_read and reduce input_uncached, holding everything else
    fixed."""
    trials = 200
    rng_low = np.random.default_rng(7)
    rng_high = np.random.default_rng(7)

    low_hit_result = _simulate_task_runs(
        _make_task(turns=5, cache_hit_rate=0.1),
        _HUGE_WINDOW_PROFILE,
        {},
        trials,
        rng_low,
        fixed_factors=None,
    )
    high_hit_result = _simulate_task_runs(
        _make_task(turns=5, cache_hit_rate=0.9),
        _HUGE_WINDOW_PROFILE,
        {},
        trials,
        rng_high,
        fixed_factors=None,
    )

    assert np.mean(high_hit_result["input_uncached"]) < np.mean(low_hit_result["input_uncached"])


def test_percentiles_are_monotonic_for_every_token_class(workload_graph, archetypes, model_profiles):
    """P95 >= P80 >= P50 must hold for every token class, at every node and
    for every presumed model, across a fully stochastic workload."""
    result = simulate(workload_graph, archetypes, model_profiles, trials=2000, seed=123)

    checked_any = False
    for node in result["nodes"].values():
        for model_percentiles in node["by_model"].values():
            for cls in TOKEN_CLASSES:
                percentiles = model_percentiles["percentiles"][cls]
                assert percentiles["p95"] >= percentiles["p80"] >= percentiles["p50"]
                checked_any = True

    assert checked_any


def test_simulate_is_deterministic_for_a_fixed_seed(workload_graph, archetypes, model_profiles):
    """Running simulate() twice with identical inputs and the same seed must
    produce byte-identical JSON output."""
    first = simulate(workload_graph, archetypes, model_profiles, trials=500, seed=99)
    second = simulate(workload_graph, archetypes, model_profiles, trials=500, seed=99)

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
