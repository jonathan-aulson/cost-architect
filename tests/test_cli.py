"""The report envelope and the engine's first callable entry point.

Before this, `simulate()` was a library plus a stdin script -- nothing served
it, and nothing wrapped its raw output in the contract downstream consumers
need. `engine.cli` closes that gap and `engine.report` builds the envelope.

The sharp edges these tests exist to hold down:

* **Task ids must include the model.** `path.stem` alone collides the moment
  two models are compared on one archetype, which is the business spec's own
  worked example -- and the collision silently DROPS one of the two models.
* **seeded_share must be cost-weighted, not counted.** One tiny calibrated
  archetype alongside one huge seeded one is ~100% guesswork, not 50%.
* **The report must disclose what it cannot model.** Period-level percentiles
  average away the archetype's own fit uncertainty; the report says so.
"""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from engine.cli import main
from engine.model_profiles import load_model_profiles
from engine.report import EPISTEMIC_UNCERTAINTY_LIMITATION, SCHEMA_VERSION, build_report

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHETYPE = REPO_ROOT / "archetypes" / "agentic_coding_medium_repo.yaml"
OTHER_ARCHETYPE = REPO_ROOT / "archetypes" / "chat_qa_light.yaml"
PROFILE_DIR = REPO_ROOT / "model_profiles"

TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)


@pytest.fixture(scope="module")
def validator():
    schema = json.loads((REPO_ROOT / "schemas" / "estimate_report.schema.json").read_text("utf-8"))
    return Draft202012Validator(schema)


def _argv(out, *extra):
    return [
        "--task", f"{ARCHETYPE}=claude-sonnet-4",
        "--model-profiles", str(PROFILE_DIR),
        "--org-id", "acme",
        "--runs-per-day", "6",
        "--active-users", "4",
        "--working-days", "20",
        "--trials", "300",
        "--seed", "42",
        "--generated-at", "2026-08-23T00:00:00+00:00",
        "--out", str(out),
        *extra,
    ]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("report") / "report.json"
    assert main(_argv(out)) == 0
    return json.loads(out.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# The report the CLI produces
# --------------------------------------------------------------------------


def test_the_cli_produces_a_schema_valid_report(report, validator):
    assert [e.message for e in validator.iter_errors(report)] == []
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["generated_at"] == "2026-08-23T00:00:00+00:00"
    assert report["trials"] == 300
    assert report["seed"] == 42


def test_limitations_carry_the_epistemic_uncertainty_disclosure(report):
    """After volume is aggregated as a sum of independent runs, per-run spread
    averages away -- and so does the archetype's own FIT uncertainty, which
    should not. The engine cannot model that yet, so the report says so."""
    assert EPISTEMIC_UNCERTAINTY_LIMITATION in report["limitations"]
    assert EPISTEMIC_UNCERTAINTY_LIMITATION == (
        "Period-level percentiles reflect run-to-run variation only. The engine does not "
        "model uncertainty in the fitted archetype parameters themselves, so a period P80 "
        "is tighter than our confidence justifies -- most of all for a seeded archetype."
    )


def test_seeded_share_is_one_for_the_shipped_seeded_archetypes(report):
    assert report["provenance"]["seeded_share"] == 1.0
    assert report["provenance"]["calibrated_share"] == 0.0
    entry = report["provenance"]["archetypes"][0]
    assert entry["archetype"] == "agentic_coding_medium_repo"
    assert entry["provenance"] == "seeded"
    assert entry["sample_size"] == 0
    assert entry["weighted_share"] == pytest.approx(1.0)


def test_the_presumed_model_is_recorded_as_an_assumption(report):
    named = {a["name"]: a for a in report["assumptions"]}
    presumed = named["presumed_model:agentic_coding_medium_repo@claude-sonnet-4"]
    assert presumed["value"] == "claude-sonnet-4"
    assert presumed["source"] == "user"
    for key in ("runs_per_day", "active_users", "working_days"):
        assert key in named, f"{key} must be shown as an assumption"


def test_model_profile_provenance_is_reported(report):
    assert report["model_profiles"] == {
        "claude-sonnet-4": {"family": "claude", "provenance": "seeded"}
    }


def test_a_per_run_node_is_reported_alongside_the_period_rollup(report):
    """The business spec tells a per-run story AND a per-period story. Both
    have to be in the document or the reader cannot tell which is which."""
    per_run = report["per_run"]
    assert per_run["node_type"] == "org"
    period_p50 = report["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"]["output"]["p50"]
    single_p50 = per_run["by_model"]["claude-sonnet-4"]["percentiles"]["output"]["p50"]
    assert 0 < single_p50 < period_p50 / 10, (single_p50, period_p50)
    assert per_run["by_model"]["claude-sonnet-4"]["expected_runs_per_period"] == pytest.approx(1.0)


def test_the_report_names_no_currency(report):
    """Token estimates only. This walks the whole finished document, which is
    the last chance to catch a price that crept in through any input."""
    forbidden = ("usd", "dollar", "price", "$", "per_mtok", "rate_card")
    seen = []

    def walk(value, trail):
        if isinstance(value, dict):
            for key, sub in value.items():
                seen.append((f"{trail}.{key}", str(key)))
                walk(sub, f"{trail}.{key}")
        elif isinstance(value, list):
            for i, sub in enumerate(value):
                walk(sub, f"{trail}[{i}]")
        elif isinstance(value, str):
            seen.append((trail, value))

    walk(report, "report")
    offenders = [(t, v) for t, v in seen if any(f in v.lower() for f in forbidden)]
    assert not offenders, offenders


def test_token_weights_are_reported_and_are_the_profiles_own(report):
    profile = load_model_profiles(PROFILE_DIR)["claude-sonnet-4"]
    assert report["token_weights"] == profile["token_weights"]
    assert set(report["token_weights"]) == set(TOKEN_CLASSES)


def test_the_report_is_deterministic(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert main(_argv(first)) == 0
    assert main(_argv(second)) == 0
    assert first.read_bytes() == second.read_bytes()


# --------------------------------------------------------------------------
# The collision that silently drops a model
# --------------------------------------------------------------------------


def test_two_models_on_one_archetype_yield_two_nodes_and_both_models(tmp_path, validator):
    out = tmp_path / "two.json"
    argv = _argv(out, "--task", f"{ARCHETYPE}=claude-opus-4")
    assert main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))

    assert [e.message for e in validator.iter_errors(report)] == []

    stem = ARCHETYPE.stem
    assert f"task:{stem}@claude-sonnet-4" in report["nodes"]
    assert f"task:{stem}@claude-opus-4" in report["nodes"]
    assert set(report["rollup"]["by_model"]) == {"claude-sonnet-4", "claude-opus-4"}
    assert set(report["model_profiles"]) == {"claude-sonnet-4", "claude-opus-4"}

    # One archetype, two models -> still ONE provenance entry.
    assert [a["archetype"] for a in report["provenance"]["archetypes"]] == [stem]


def test_two_archetypes_are_both_reported(tmp_path):
    out = tmp_path / "two_arch.json"
    assert main(_argv(out, "--task", f"{OTHER_ARCHETYPE}=claude-sonnet-4")) == 0
    report = json.loads(out.read_text(encoding="utf-8"))

    archetypes = {a["archetype"]: a for a in report["provenance"]["archetypes"]}
    assert set(archetypes) == {"agentic_coding_medium_repo", "chat_qa_light"}
    total = sum(a["weighted_share"] for a in archetypes.values())
    assert total == pytest.approx(1.0)
    # The agentic archetype dwarfs a light chat turn; the share must show it.
    assert archetypes["agentic_coding_medium_repo"]["weighted_share"] > 0.9


# --------------------------------------------------------------------------
# Failure modes
# --------------------------------------------------------------------------


def test_an_unknown_model_exits_2_and_names_the_known_models(tmp_path, capsys):
    code = main(_argv(tmp_path / "x.json", "--task", f"{ARCHETYPE}=gpt-9-ultra"))
    assert code == 2
    err = capsys.readouterr().err
    assert "gpt-9-ultra" in err
    assert "claude-sonnet-4" in err, "the operator must be told which models DO exist"


def test_a_malformed_task_argument_exits_2(tmp_path, capsys):
    code = main([
        "--task", str(ARCHETYPE),
        "--model-profiles", str(PROFILE_DIR),
        "--generated-at", "2026-08-23T00:00:00+00:00",
        "--out", str(tmp_path / "x.json"),
    ])
    assert code == 2
    assert "PATH=MODEL_ID" in capsys.readouterr().err


def test_a_missing_archetype_file_exits_2(tmp_path, capsys):
    code = main(_argv(tmp_path / "x.json", "--task", f"{tmp_path / 'nope.yaml'}=claude-sonnet-4"))
    assert code == 2
    assert "nope.yaml" in capsys.readouterr().err


def test_no_task_exits_2(tmp_path, capsys):
    code = main(["--model-profiles", str(PROFILE_DIR), "--out", str(tmp_path / "x.json")])
    assert code == 2
    assert "--task" in capsys.readouterr().err


def test_the_report_goes_to_stdout_when_no_out_is_given(capsys):
    argv = [
        "--task", f"{ARCHETYPE}=claude-sonnet-4",
        "--model-profiles", str(PROFILE_DIR),
        "--trials", "100", "--seed", "1",
        "--generated-at", "2026-08-23T00:00:00+00:00",
    ]
    assert main(argv) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema_version"] == SCHEMA_VERSION


# --------------------------------------------------------------------------
# build_report, directly
# --------------------------------------------------------------------------


def _percentiles(scale):
    return {cls: {"p50": scale, "p80": scale * 2, "p95": scale * 3} for cls in TOKEN_CLASSES}


def _node(node_type, node_id, scale):
    return {
        "node_type": node_type,
        "node_id": node_id,
        "by_model": {
            "m": {
                "percentiles": _percentiles(scale),
                "event_rates": {"overflow": 0.0, "threshold_crossed": 0.0},
                "expected_runs_per_period": 10.0,
            }
        },
    }


def _fake_profile():
    return {
        "model_id": "m",
        "display_name": "M",
        "family": "testfam",
        "source": "unit test",
        "last_reviewed": "2026-08-23",
        "context_window": 200000,
        "long_context_threshold": 150000,
        "reasoning_configured": False,
        "cache_write_ratio": 0.25,
        "token_weights": {cls: 1.0 for cls in TOKEN_CLASSES},
        "field_provenance": {
            "context_window": "published",
            "long_context_threshold": "published",
            "reasoning_configured": "published",
            "cache_write_ratio": "published",
            "token_weights": "published",
        },
    }


def test_seeded_share_is_cost_weighted_not_counted(validator):
    """One huge seeded archetype and one tiny calibrated one is ~90% guesswork.
    Counting archetypes would call it 50% and badly overstate the calibration."""
    rollup = _node("org", "o", 1000.0)
    simulation = {
        "trials": 100,
        "seed": 1,
        "nodes": {
            "task:big_seeded@m": _node("task", "big_seeded@m", 900.0),
            "task:tiny_calibrated@m": _node("task", "tiny_calibrated@m", 100.0),
            "org:o": rollup,
        },
        "rollup": rollup,
        "tornado": [],
        "per_run": _node("org", "o", 1.0),
    }
    docs = {
        "big_seeded": {"archetype": "big_seeded", "provenance": "seeded", "sample_size": 0},
        "tiny_calibrated": {
            "archetype": "tiny_calibrated",
            "provenance": "calibrated",
            "sample_size": 60,
            "drift": False,
            "carried_forward": ["retry_rate"],
        },
    }

    report = build_report(
        simulation, docs, {"m": _fake_profile()}, [], generated_at="2026-08-23T00:00:00+00:00"
    )

    assert report["provenance"]["seeded_share"] == pytest.approx(0.9)
    assert report["provenance"]["calibrated_share"] == pytest.approx(0.1)
    assert [e.message for e in validator.iter_errors(report)] == []

    entries = {a["archetype"]: a for a in report["provenance"]["archetypes"]}
    assert entries["tiny_calibrated"]["carried_forward"] == ["retry_rate"]
    assert entries["tiny_calibrated"]["drift"] is False
    assert entries["big_seeded"]["weighted_share"] == pytest.approx(0.9)


def test_build_report_does_not_mutate_the_assumptions_it_is_given():
    simulation = {
        "trials": 10,
        "seed": 1,
        "nodes": {"task:a@m": _node("task", "a@m", 1.0), "org:o": _node("org", "o", 1.0)},
        "rollup": _node("org", "o", 1.0),
        "tornado": [],
    }
    assumptions = [{"name": "x", "value": 1, "source": "user"}]
    build_report(
        simulation,
        {"a": {"archetype": "a", "provenance": "seeded", "sample_size": 0}},
        {"m": _fake_profile()},
        assumptions,
        generated_at="2026-08-23T00:00:00+00:00",
    )
    assert assumptions == [{"name": "x", "value": 1, "source": "user"}]


def test_build_report_rejects_a_task_node_with_no_archetype_document():
    simulation = {
        "trials": 10,
        "seed": 1,
        "nodes": {"task:ghost@m": _node("task", "ghost@m", 1.0), "org:o": _node("org", "o", 1.0)},
        "rollup": _node("org", "o", 1.0),
        "tornado": [],
    }
    with pytest.raises(ValueError, match="ghost"):
        build_report(simulation, {}, {"m": _fake_profile()}, [],
                     generated_at="2026-08-23T00:00:00+00:00")


def test_disagreeing_token_weights_are_disclosed(validator):
    """Two models with different weights cannot share one top-level weight set.
    The report picks the dominant model's and says that it did."""
    other = _fake_profile()
    other["model_id"] = "n"
    other["token_weights"] = {cls: 2.0 for cls in TOKEN_CLASSES}

    rollup = {
        "node_type": "org",
        "node_id": "o",
        "by_model": {
            "m": _node("org", "o", 900.0)["by_model"]["m"],
            "n": _node("org", "o", 100.0)["by_model"]["m"],
        },
    }
    simulation = {
        "trials": 10,
        "seed": 1,
        "nodes": {
            "task:a@m": _node("task", "a@m", 900.0),
            "task:a@n": {**_node("task", "a@n", 100.0),
                         "by_model": {"n": _node("task", "a@n", 100.0)["by_model"]["m"]}},
            "org:o": rollup,
        },
        "rollup": rollup,
        "tornado": [],
    }
    report = build_report(
        simulation,
        {"a": {"archetype": "a", "provenance": "seeded", "sample_size": 0}},
        {"m": _fake_profile(), "n": other},
        [],
        generated_at="2026-08-23T00:00:00+00:00",
    )
    assert [e.message for e in validator.iter_errors(report)] == []
    assert report["token_weights"]["output"] == 1.0
    assert any("token_weights" in limitation for limitation in report["limitations"])
    assert any(a["name"] == "token_weights_reference_model" for a in report["assumptions"])
