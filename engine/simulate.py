"""Pure functions for running the Cost Architect Monte Carlo engine.

This module simulates token consumption for a hierarchy of
org -> team -> project -> task workloads, per a "presumed model" chosen for
each task. Everything here is a pure function of its inputs plus an explicit
random seed: no network access, no file I/O (other than the optional
``__main__`` convenience block), and no mutable module-level state.

Input schema
------------
``workload_graph`` is a nested dict::

    {
      "org_id": "org1",
      "volume": {"working_days": <spec-or-number>, ...},   # optional
      "teams": [
        {
          "team_id": "team1",
          "volume": {...},                                  # optional
          "projects": [
            {
              "project_id": "proj1",
              "volume": {...},                               # optional
              "tasks": [
                {
                  "task_id": "task1",
                  "presumed_model": "gpt-4o",
                  "system_tokens": <spec-or-number>,
                  "tools_tokens": <spec-or-number>,
                  "tool_result_size": <spec-or-name>,
                  "turns_per_run": <spec-or-name>,
                  "cache_hit_rate": <spec-or-name>,
                  "output_per_turn": <spec-or-name>,
                  "retry_rate": <spec-or-name>,
                  "reasoning_multiplier": <spec-or-name>,     # optional
                  "volume": {"runs_per_day": ..., "active_users": ...}
                },
                ...
              ]
            }, ...
          ]
        }, ...
      ]
    }

Any parameter value may be:
  * a literal number (treated as a constant distribution),
  * a distribution spec dict, e.g. ``{"dist": "lognormal", "mu": 6, "sigma": 0.8}``, or
  * a string naming an entry in ``archetypes`` (fitted-distribution specs,
    typically produced by ``refit/refit.py`` from telemetry).

``volume`` blocks may appear at the org, team, project, and/or task level and
may define any of ``runs_per_day``, ``active_users``, ``working_days``. Each
present key is sampled once per trial at its level and the samples are
multiplied down the hierarchy to produce a per-trial run-count multiplier for
each task. Missing keys default to a multiplier of 1 (no scaling).

``model_profiles`` is a dict keyed by model_id::

    {
      "gpt-4o": {
        "context_window": 128000,
        "long_context_threshold": 200000,
        "reasoning_configured": False,
        "cache_write_ratio": 0.3,   # fraction of non-cache-read input written to cache
      },
      ...
    }
"""

from __future__ import annotations

import json
from typing import Any, Mapping, MutableMapping

import numpy as np

try:  # pragma: no cover - import shim for running as a standalone script
    from .distributions import build_sampler
except ImportError:  # pragma: no cover
    from distributions import build_sampler

try:  # pragma: no cover - import shim for running as a standalone script
    from .aggregate import aggregate_independent_runs
except ImportError:  # pragma: no cover
    from aggregate import aggregate_independent_runs


TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)

# Named assumptions that participate in the one-at-a-time tornado sensitivity
# analysis. These correspond to the stochastic knobs a task or volume block
# may define.
FACTOR_NAMES = (
    "turns_per_run",
    "tool_result_size",
    "cache_hit_rate",
    "output_per_turn",
    "retry_rate",
    "reasoning_multiplier",
    "runs_per_day",
    "active_users",
    "working_days",
)

_MEDIAN_SAMPLE_SIZE = 2000


def _resolve_spec(value: Any, archetypes: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve a task/volume parameter value into a distribution spec dict."""
    if isinstance(value, Mapping) and "dist" in value:
        return value
    if isinstance(value, str):
        try:
            return archetypes[value]
        except KeyError as exc:
            raise KeyError(f"Unknown archetype reference: {value!r}") from exc
    if isinstance(value, (int, float)):
        return {"dist": "constant", "value": value}
    if value is None:
        return {"dist": "constant", "value": 0}
    raise TypeError(f"Cannot resolve a distribution spec from value: {value!r}")


def _sample_factor(
    name: str,
    value: Any,
    size: int,
    archetypes: Mapping[str, Any],
    rng: np.random.Generator,
    fixed_factors: frozenset[str] | None,
) -> np.ndarray:
    """Sample `size` draws for a named factor, honoring one-at-a-time fixing.

    When ``name`` is in ``fixed_factors`` the factor is held constant at its
    distribution's median (estimated from a large auxiliary sample) instead
    of varying per trial. This is the mechanism behind the tornado analysis:
    holding every other factor fixed isolates the variance contributed by
    the one factor left stochastic.
    """
    spec = _resolve_spec(value, archetypes)
    sampler = build_sampler(spec, rng)
    if fixed_factors and name in fixed_factors:
        reference_sample = sampler(max(size, _MEDIAN_SAMPLE_SIZE))
        return np.full(size, float(np.median(reference_sample)))
    return sampler(size)


def _sample_level_multiplier(
    volume_spec: Mapping[str, Any] | None,
    trials: int,
    archetypes: Mapping[str, Any],
    rng: np.random.Generator,
    fixed_factors: frozenset[str] | None,
) -> np.ndarray:
    """Sample this hierarchy level's volume multiplier (runs_per_day *
    active_users * working_days, using only the keys that are present).
    """
    multiplier = np.ones(trials)
    if not volume_spec:
        return multiplier
    for name in ("runs_per_day", "active_users", "working_days"):
        if name not in volume_spec:
            continue
        sampled = _sample_factor(name, volume_spec[name], trials, archetypes, rng, fixed_factors)
        multiplier = multiplier * np.maximum(sampled, 0.0)
    return multiplier


def _simulate_task_runs(
    task: Mapping[str, Any],
    model_profile: Mapping[str, Any],
    archetypes: Mapping[str, Any],
    trials: int,
    rng: np.random.Generator,
    fixed_factors: frozenset[str] | None,
) -> dict[str, np.ndarray]:
    """Simulate one run of ``task`` for each of ``trials`` Monte Carlo trials.

    Implements the context-accumulation loop explicitly turn-by-turn (never
    ``avg_input * turns``): at each turn, input tokens are
    ``system_tokens + tools_tokens + accumulated_history + tool_result_size``,
    and accumulated_history grows by the previous turn's (input + output).
    Returns per-trial arrays for each token class plus overflow/threshold
    event flags.
    """
    context_window = float(model_profile.get("context_window", 10**9))
    long_context_threshold = float(model_profile.get("long_context_threshold", 200_000))
    cache_write_ratio = float(model_profile.get("cache_write_ratio", 0.3))
    reasoning_configured = bool(model_profile.get("reasoning_configured", False))

    turn_count_raw = _sample_factor(
        "turns_per_run", task["turns_per_run"], trials, archetypes, rng, fixed_factors
    )
    turn_count = np.maximum(1, np.round(turn_count_raw)).astype(int)
    max_turns = int(turn_count.max())

    system_tokens = _sample_factor(
        "system_tokens", task.get("system_tokens", 0), trials, archetypes, rng, fixed_factors
    )
    tools_tokens = _sample_factor(
        "tools_tokens", task.get("tools_tokens", 0), trials, archetypes, rng, fixed_factors
    )

    accumulated_history = np.zeros(trials)
    totals: dict[str, np.ndarray] = {cls: np.zeros(trials) for cls in TOKEN_CLASSES}
    overflow_flag = np.zeros(trials, dtype=bool)
    threshold_flag = np.zeros(trials, dtype=bool)
    # Once a trial's run has been truncated by the context window, it stops
    # accumulating further history (the run is considered capped).
    truncated = np.zeros(trials, dtype=bool)

    for t in range(max_turns):
        active = (t < turn_count) & (~truncated)
        if not active.any():
            continue

        tool_result = _sample_factor(
            "tool_result_size", task.get("tool_result_size", 0), trials, archetypes, rng, fixed_factors
        )
        if t == 0 and "first_turn_input" in task:
            # Calibrated archetypes (see refit.py / engine/archetype_loader.py)
            # fit a dedicated first_turn_input distribution from real
            # telemetry rather than tool_result_size, because a run's first
            # call has no accumulated_history yet and its measured input
            # already bundles whatever system/tool overhead really occurred.
            # Use it directly for turn 0's input; feed the same sampled value
            # in as this turn's "tool_result" so the history-growth formula
            # below (accumulated_history += tool_result + output_t) correctly
            # carries forward the whole first-turn input, not just a
            # tool_result_size draw layered under system_tokens/tools_tokens.
            input_t = _sample_factor(
                "first_turn_input", task["first_turn_input"], trials, archetypes, rng, fixed_factors
            )
            tool_result = input_t
        else:
            input_t = system_tokens + tools_tokens + accumulated_history + tool_result

        cache_hit_rate = np.clip(
            _sample_factor(
                "cache_hit_rate", task.get("cache_hit_rate", 0), trials, archetypes, rng, fixed_factors
            ),
            0.0,
            1.0,
        )
        cache_read = input_t * cache_hit_rate
        non_read = input_t - cache_read
        cache_write = non_read * cache_write_ratio
        uncached = non_read - cache_write

        output_base = _sample_factor(
            "output_per_turn", task.get("output_per_turn", 0), trials, archetypes, rng, fixed_factors
        )
        if reasoning_configured:
            reasoning_multiplier = np.maximum(
                _sample_factor(
                    "reasoning_multiplier",
                    task.get("reasoning_multiplier", {"dist": "constant", "value": 1.0}),
                    trials,
                    archetypes,
                    rng,
                    fixed_factors,
                ),
                1.0,
            )
            output_reasoning_t = output_base * (reasoning_multiplier - 1.0)
        else:
            output_reasoning_t = np.zeros(trials)
        output_t = output_base + output_reasoning_t

        retry_rate = np.clip(
            _sample_factor(
                "retry_rate", task.get("retry_rate", 0), trials, archetypes, rng, fixed_factors
            ),
            0.0,
            1.0,
        )
        retried = rng.random(trials) < retry_rate
        retry_multiplier = np.where(retried, 2.0, 1.0)

        # Context window truncation: input_t already represents the FULL
        # context sent this turn (it already includes accumulated_history
        # via the input_t formula above), so the budget check compares it
        # directly. Adding accumulated_history again here would double-count
        # prior turns' context on every comparison and on every history
        # update below, causing near-exponential (not merely superlinear)
        # runaway growth -- that was a real bug in an earlier version of
        # this loop and is exactly why it's called out here.
        over_budget = active & (input_t > context_window)
        input_t_capped = np.where(over_budget, context_window, input_t)
        scale = np.divide(
            input_t_capped, input_t, out=np.ones_like(input_t), where=input_t > 0
        )
        cache_read = cache_read * scale
        cache_write = cache_write * scale
        uncached = uncached * scale

        overflow_flag = overflow_flag | over_budget
        threshold_flag = threshold_flag | (active & (input_t >= long_context_threshold))

        totals["input_uncached"] += np.where(active, uncached * retry_multiplier, 0.0)
        totals["input_cache_write"] += np.where(active, cache_write * retry_multiplier, 0.0)
        totals["input_cache_read"] += np.where(active, cache_read * retry_multiplier, 0.0)
        # "output" and "output_reasoning" are reported as non-overlapping
        # components of total output tokens (mirroring how input_uncached /
        # input_cache_write / input_cache_read subdivide total input) -- so
        # totals["output"] holds base (non-reasoning) tokens only here, and
        # totals["output_reasoning"] below holds the reasoning-only overage.
        # Summing both gives the true total output tokens billed for the turn.
        totals["output"] += np.where(active, output_base * retry_multiplier, 0.0)
        totals["output_reasoning"] += np.where(active, output_reasoning_t * retry_multiplier, 0.0)

        newly_truncated = active & over_budget
        grows = active & ~newly_truncated
        # Only the marginal new content this turn (the tool result plus the
        # model's output) is folded into the running history. system_tokens/
        # tools_tokens are re-added fresh each turn via input_t's own formula
        # (they represent a system prompt/tool schema resent every call, not
        # part of the growing transcript), so accumulating input_t itself
        # here (which already contains accumulated_history) would double-
        # count prior turns' context on every turn. This matches refit.py's
        # own marginal-tool-result derivation (input[t] - (input[t-1] +
        # output[t-1])), which only recovers tool_result_t correctly under
        # this same accumulation rule.
        accumulated_history = np.where(
            grows, accumulated_history + tool_result + output_t, accumulated_history
        )
        truncated = truncated | newly_truncated

    return {
        **totals,
        "overflow": overflow_flag.astype(float),
        "threshold_crossed": threshold_flag.astype(float),
    }


def _percentiles(totals: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        cls: {
            "p50": float(np.percentile(arr, 50)),
            "p80": float(np.percentile(arr, 80)),
            "p95": float(np.percentile(arr, 95)),
        }
        for cls, arr in totals.items()
    }


def _new_model_accumulator(trials: int) -> dict[str, Any]:
    return {
        "totals": {cls: np.zeros(trials) for cls in TOKEN_CLASSES},
        "overflow_sum": 0.0,
        "overflow_weight": 0.0,
        "threshold_sum": 0.0,
        "threshold_weight": 0.0,
    }


def _merge_accumulator(dest: MutableMapping[str, Any], model_id: str, src: Mapping[str, Any], trials: int) -> None:
    entry = dest.setdefault(model_id, _new_model_accumulator(trials))
    for cls in TOKEN_CLASSES:
        entry["totals"][cls] = entry["totals"][cls] + src["totals"][cls]
    entry["overflow_sum"] += src["overflow_sum"]
    entry["overflow_weight"] += src["overflow_weight"]
    entry["threshold_sum"] += src["threshold_sum"]
    entry["threshold_weight"] += src["threshold_weight"]


def _build_node(node_type: str, node_id: str, by_model: Mapping[str, Any]) -> dict[str, Any]:
    def _rate(sum_: float, weight: float) -> float:
        return (sum_ / weight) if weight > 0 else 0.0

    return {
        "node_type": node_type,
        "node_id": node_id,
        "by_model": {
            model_id: {
                "percentiles": _percentiles(acc["totals"]),
                "event_rates": {
                    "overflow": _rate(acc["overflow_sum"], acc["overflow_weight"]),
                    "threshold_crossed": _rate(acc["threshold_sum"], acc["threshold_weight"]),
                },
                "expected_runs_per_period": acc["overflow_weight"],
            }
            for model_id, acc in by_model.items()
        },
    }


def _run_graph(
    workload_graph: Mapping[str, Any],
    archetypes: Mapping[str, Any],
    model_profiles: Mapping[str, Any],
    trials: int,
    rng: np.random.Generator,
    fixed_factors: frozenset[str] | None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Walk the org -> team -> project -> task hierarchy once, returning the
    per-node result tree plus a per-trial grand-total token count (summed
    across all token classes and all tasks) used for sensitivity analysis.
    """
    nodes: dict[str, Any] = {}
    grand_total = np.zeros(trials)

    org_id = str(workload_graph.get("org_id", "org"))
    org_mult = _sample_level_multiplier(workload_graph.get("volume"), trials, archetypes, rng, fixed_factors)
    org_by_model: dict[str, Any] = {}

    for team in workload_graph.get("teams", []):
        team_id = str(team.get("team_id", "team"))
        team_mult = org_mult * _sample_level_multiplier(team.get("volume"), trials, archetypes, rng, fixed_factors)
        team_by_model: dict[str, Any] = {}

        for project in team.get("projects", []):
            project_id = str(project.get("project_id", "project"))
            project_mult = team_mult * _sample_level_multiplier(
                project.get("volume"), trials, archetypes, rng, fixed_factors
            )
            project_by_model: dict[str, Any] = {}

            for task in project.get("tasks", []):
                task_id = str(task["task_id"])
                model_id = task["presumed_model"]
                if model_id not in model_profiles:
                    raise KeyError(f"Task {task_id!r} references unknown model_id {model_id!r}")
                model_profile = model_profiles[model_id]

                task_mult = project_mult * _sample_level_multiplier(
                    task.get("volume"), trials, archetypes, rng, fixed_factors
                )
                run_result = _simulate_task_runs(task, model_profile, archetypes, trials, rng, fixed_factors)

                # A period total is the SUM of task_mult independent runs, not
                # one run scaled by task_mult -- see engine/aggregate.py.
                task_totals = aggregate_independent_runs(
                    run_result, task_mult, rng, TOKEN_CLASSES
                )
                # TOKEN_CLASSES are now non-overlapping (output vs.
                # output_reasoning), so a plain sum is the true grand total.
                grand_total += sum(task_totals.values())

                expected_runs = float(np.mean(task_mult))
                task_acc = _new_model_accumulator(trials)
                task_acc["totals"] = task_totals
                task_acc["overflow_sum"] = float(np.mean(run_result["overflow"])) * expected_runs
                task_acc["overflow_weight"] = expected_runs
                task_acc["threshold_sum"] = float(np.mean(run_result["threshold_crossed"])) * expected_runs
                task_acc["threshold_weight"] = expected_runs

                nodes[f"task:{task_id}"] = _build_node("task", task_id, {model_id: task_acc})
                _merge_accumulator(project_by_model, model_id, task_acc, trials)

            nodes[f"project:{project_id}"] = _build_node("project", project_id, project_by_model)
            for model_id, acc in project_by_model.items():
                _merge_accumulator(team_by_model, model_id, acc, trials)

        nodes[f"team:{team_id}"] = _build_node("team", team_id, team_by_model)
        for model_id, acc in team_by_model.items():
            _merge_accumulator(org_by_model, model_id, acc, trials)

    nodes[f"org:{org_id}"] = _build_node("org", org_id, org_by_model)
    return nodes, grand_total


def simulate(
    workload_graph: Mapping[str, Any],
    archetypes: Mapping[str, Any],
    model_profiles: Mapping[str, Any],
    trials: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full token-vector Monte Carlo simulation.

    Pure function: identical inputs (including ``seed``) always produce
    identical output, and no network or filesystem access happens here.
    Returns a JSON-serializable dict with per-node and rolled-up P50/P80/P95
    token percentiles per presumed model, event rates (context overflow and
    long-context threshold crossings), and a one-at-a-time tornado
    sensitivity ranking of variance contribution per assumption.
    """
    archetypes = archetypes or {}
    rng = np.random.default_rng(seed)

    nodes, baseline_total = _run_graph(workload_graph, archetypes, model_profiles, trials, rng, fixed_factors=None)
    baseline_variance = float(np.var(baseline_total))

    tornado = []
    for factor in FACTOR_NAMES:
        fixed = frozenset(FACTOR_NAMES) - {factor}
        _, factor_total = _run_graph(workload_graph, archetypes, model_profiles, trials, rng, fixed_factors=fixed)
        factor_variance = float(np.var(factor_total))
        variance_share = (factor_variance / baseline_variance) if baseline_variance > 0 else 0.0
        tornado.append(
            {
                "assumption": factor,
                "variance": factor_variance,
                "variance_share": variance_share,
            }
        )
    tornado.sort(key=lambda item: item["variance"], reverse=True)

    org_id = str(workload_graph.get("org_id", "org"))
    return {
        "trials": trials,
        "seed": seed,
        "nodes": nodes,
        "rollup": nodes.get(f"org:{org_id}"),
        "tornado": tornado,
    }


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    import pathlib
    import sys

    if not sys.stdin.isatty():
        # Support `python engine/simulate.py < some_input.json`.
        payload = json.load(sys.stdin)
    else:
        # Default sandbox behavior: load input.json from the working dir.
        input_path = pathlib.Path.cwd() / "input.json"
        with open(input_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

    result = simulate(
        workload_graph=payload["workload_graph"],
        archetypes=payload.get("archetypes", {}),
        model_profiles=payload["model_profiles"],
        trials=payload.get("trials", 10000),
        seed=payload.get("seed", 42),
    )
    print(json.dumps(result, indent=2))

