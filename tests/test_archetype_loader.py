"""Tests for engine.archetype_loader: the bridge that turns a refit.py-schema
archetype YAML file into a task dict simulate() can actually consume.

Before this module existed, calibrated/seeded archetype YAML files (nested
under a "fitted" key, with a first_turn_input feature simulate.py's turn loop
had no way to use) could not flow into an estimate at all -- this test proves
an end-to-end path from a real seeded archetype file through simulate().
"""

from pathlib import Path

import pytest

from engine.archetype_loader import build_task_from_archetype, load_archetype_task_fields
from engine.simulate import simulate

ARCHETYPES_DIR = Path(__file__).resolve().parent.parent / "archetypes"


def test_load_archetype_task_fields_returns_known_dist_specs():
    fields = load_archetype_task_fields(ARCHETYPES_DIR / "chat_qa_light.yaml")

    assert "first_turn_input" in fields
    assert "turns_per_run" in fields
    for spec in fields.values():
        assert "dist" in spec


def test_seeded_archetype_flows_end_to_end_through_simulate():
    """A hand-seeded archetype YAML must be usable as a real task input to
    simulate(), including turn-0 use of first_turn_input, without raising
    and while producing sane monotonic percentiles."""
    task = build_task_from_archetype(
        ARCHETYPES_DIR / "agentic_coding_medium_repo.yaml",
        task_id="agentic_task",
        presumed_model="claude-sonnet-4",
    )

    workload_graph = {
        "org_id": "org",
        "teams": [
            {
                "team_id": "team",
                "projects": [
                    {
                        "project_id": "project",
                        "tasks": [task],
                    }
                ],
            }
        ],
    }
    model_profiles = {
        "claude-sonnet-4": {
            "context_window": 200_000,
            "long_context_threshold": 150_000,
            "reasoning_configured": True,
            "cache_write_ratio": 0.25,
        }
    }

    result = simulate(workload_graph, archetypes={}, model_profiles=model_profiles, trials=500, seed=1)

    node = next(iter(result["nodes"].values()))
    percentiles = node["by_model"]["claude-sonnet-4"]["percentiles"]
    for cls_percentiles in percentiles.values():
        assert cls_percentiles["p95"] >= cls_percentiles["p80"] >= cls_percentiles["p50"]
        assert cls_percentiles["p50"] >= 0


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


def _write_archetype_with_extra_fitted_key(tmp_path, extra_key):
    """An archetype whose `fitted` section carries a key simulate.py has no
    field for -- exactly what refit's merge-and-carry-forward writer produces
    when a previously fitted feature loses its fitter (spec R10/N11)."""
    path = tmp_path / "carried_forward.yaml"
    path.write_text(
        "archetype: carried_forward\n"
        "provenance: calibrated\n"
        "fitted:\n"
        "  turns_per_run:\n"
        "    dist: negbinom\n"
        "    r: 4\n"
        "    p: 0.4\n"
        "  output_per_turn:\n"
        "    dist: lognormal\n"
        "    mu: 6.9\n"
        "    sigma: 0.6\n"
        f"  {extra_key}:\n"
        "    dist: lognormal\n"
        "    mu: 1.0\n"
        "    sigma: 0.2\n",
        encoding="utf-8",
    )
    return path


def test_carried_forward_fitted_key_loads_and_is_skipped_with_a_warning(tmp_path):
    path = _write_archetype_with_extra_fitted_key(tmp_path, "zero_output_turns")

    with pytest.warns(UserWarning, match="zero_output_turns"):
        fields = load_archetype_task_fields(path)

    assert "zero_output_turns" not in fields
    assert set(fields) == {"turns_per_run", "output_per_turn"}


def test_strict_still_raises_on_an_unknown_fitted_key(tmp_path):
    path = _write_archetype_with_extra_fitted_key(tmp_path, "zero_output_turns")

    with pytest.raises(ValueError, match="zero_output_turns"):
        load_archetype_task_fields(path, strict=True)


def test_a_carried_forward_archetype_still_reaches_the_engine(tmp_path):
    """The point of the skip: an archetype that has earned a carried-forward
    key must still produce a runnable estimate, not crash the loader."""
    path = _write_archetype_with_extra_fitted_key(tmp_path, "zero_output_turns")

    with pytest.warns(UserWarning):
        task = build_task_from_archetype(path, "t1", "m", volume={"runs_per_day": 3})

    assert "zero_output_turns" not in task
    result = simulate(_graph(task), {}, _profiles(), trials=200, seed=5)
    p50 = result["rollup"]["by_model"]["m"]["percentiles"]["output"]["p50"]
    assert p50 > 0
