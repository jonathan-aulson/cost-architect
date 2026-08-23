"""Tests for engine.simulate covering the Monte Carlo engine's contract:
superlinear context growth, cache mechanics, percentile ordering, and
determinism under a fixed seed.
"""

import json
from pathlib import Path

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


REPO_ROOT = Path(__file__).resolve().parents[1]


def _single_task_graph_for_determinism():
    """A single-task graph built from literal distribution specs, so the
    subprocess in the cross-process determinism test needs nothing but the
    engine itself (no archetype-name references to resolve)."""
    return {
        "org_id": "det_org",
        "teams": [
            {
                "team_id": "det_team",
                "projects": [
                    {
                        "project_id": "det_project",
                        "tasks": [
                            {
                                "task_id": "det_task",
                                "presumed_model": "gpt-4o",
                                "system_tokens": 800,
                                "tools_tokens": 300,
                                "tool_result_size": {"dist": "lognormal", "mu": 6.0, "sigma": 0.7},
                                "turns_per_run": {"dist": "negbinom", "r": 4, "p": 0.5},
                                "cache_hit_rate": {"dist": "beta", "a": 5, "b": 2},
                                "output_per_turn": {"dist": "lognormal", "mu": 5.5, "sigma": 0.6},
                                "retry_rate": {"dist": "beta", "a": 1, "b": 20},
                                "volume": {"runs_per_day": 3, "working_days": 20},
                            }
                        ],
                    }
                ],
            }
        ],
    }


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
