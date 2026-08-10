"""Tests for engine.archetype_loader: the bridge that turns a refit.py-schema
archetype YAML file into a task dict simulate() can actually consume.

Before this module existed, calibrated/seeded archetype YAML files (nested
under a "fitted" key, with a first_turn_input feature simulate.py's turn loop
had no way to use) could not flow into an estimate at all -- this test proves
an end-to-end path from a real seeded archetype file through simulate().
"""

from pathlib import Path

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
