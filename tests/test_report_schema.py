"""The estimate report contract.

Everything that leaves the engine -- to the gateway, to a persona, to the UI --
is one JSON document. This test pins that document's shape so a downstream
consumer can rely on it, and so the two invariants the business spec cares
about are enforced mechanically rather than by convention:

* every one of the five token classes is always present, so a consumer never
  has to guess whether a missing class means zero or means "not reported"; and
* **no currency amounts anywhere.** The engine reports relative token weights
  only. A report carrying ``estimated_cost_usd`` must be REJECTED, not merely
  ignored -- ``additionalProperties: false`` at every level is what makes that
  true, and it is the one place the invariant can be enforced.
"""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "estimate_report.schema.json"

TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)


@pytest.fixture(scope="module")
def validator():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _percentiles():
    return {cls: {"p50": 1.0, "p80": 2.0, "p95": 3.0} for cls in TOKEN_CLASSES}


def _node(node_type="org", node_id="acme"):
    return {
        "node_type": node_type,
        "node_id": node_id,
        "by_model": {
            "claude-sonnet-4": {
                "percentiles": _percentiles(),
                "event_rates": {"overflow": 0.0, "threshold_crossed": 0.25},
                "expected_runs_per_period": 480.0,
            }
        },
    }


def _report():
    return {
        "schema_version": "1.0.0",
        "generated_at": "2026-08-23T00:00:00+00:00",
        "trials": 2000,
        "seed": 42,
        "token_weights": {cls: 1.0 for cls in TOKEN_CLASSES},
        "assumptions": [
            {"name": "presumed_model", "value": "claude-sonnet-4", "source": "user"},
            {"name": "working_days", "value": 20, "source": "default", "note": "a month"},
        ],
        "provenance": {
            "seeded_share": 1.0,
            "calibrated_share": 0.0,
            "archetypes": [
                {
                    "archetype": "agentic_coding_medium_repo",
                    "provenance": "seeded",
                    "sample_size": 0,
                    "drift": False,
                    "carried_forward": ["retry_rate"],
                    "weighted_share": 1.0,
                }
            ],
        },
        "model_profiles": {"claude-sonnet-4": {"family": "claude", "provenance": "seeded"}},
        "rollup": _node(),
        "tornado": [{"assumption": "runs_per_day", "variance": 1.5e13, "variance_share": 0.32}],
        "limitations": ["Period-level percentiles reflect run-to-run variation only."],
    }


def _errors(validator, report):
    return [e.message for e in validator.iter_errors(report)]


def test_a_minimal_report_is_valid(validator):
    assert _errors(validator, _report()) == []


def test_optional_blocks_are_accepted(validator):
    report = _report()
    report["estimate_id"] = "golden"
    report["nodes"] = {"task:t1": _node("task", "t1")}
    report["per_run"] = _node()
    assert _errors(validator, report) == []


def test_missing_rollup_is_rejected(validator):
    report = _report()
    del report["rollup"]
    assert _errors(validator, report)


def test_missing_limitations_is_rejected(validator):
    """The report must be able to carry the epistemic-uncertainty disclosure,
    so the field is required even when the list would be empty."""
    report = _report()
    del report["limitations"]
    assert _errors(validator, report)


def test_currency_amounts_are_rejected(validator):
    """The no-dollars invariant. Token estimates only; relative weights only."""
    report = _report()
    report["estimated_cost_usd"] = 1234.56
    assert _errors(validator, report), "a report carrying a currency amount must be rejected"


def test_currency_amounts_are_rejected_deep_in_the_tree(validator):
    """A cost field smuggled into a per-model block must be rejected too --
    'additionalProperties: false at the top level only' would let it through."""
    report = _report()
    report["rollup"]["by_model"]["claude-sonnet-4"]["estimated_cost_usd"] = 12.0
    assert _errors(validator, report)


def test_a_missing_token_class_is_rejected(validator):
    for cls in TOKEN_CLASSES:
        report = _report()
        del report["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"][cls]
        assert _errors(validator, report), f"dropping {cls} from percentiles must be rejected"

        weights = _report()
        del weights["token_weights"][cls]
        assert _errors(validator, weights), f"dropping {cls} from token_weights must be rejected"


def test_an_unknown_token_class_is_rejected(validator):
    report = _report()
    report["token_weights"]["input_freeform"] = 1.0
    assert _errors(validator, report)


def test_negative_token_counts_are_rejected(validator):
    report = _report()
    report["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"]["output"]["p50"] = -1.0
    assert _errors(validator, report)


def test_assumption_source_is_an_enum(validator):
    report = _report()
    report["assumptions"][0]["source"] = "vibes"
    assert _errors(validator, report)

    ok = _report()
    for source in ("user", "default", "archetype", "model_profile"):
        ok["assumptions"][0]["source"] = source
        assert _errors(validator, ok) == []


def test_provenance_shares_are_bounded(validator):
    report = _report()
    report["provenance"]["seeded_share"] = 1.5
    assert _errors(validator, report)


def test_archetype_provenance_is_an_enum(validator):
    report = _report()
    report["provenance"]["archetypes"][0]["provenance"] = "vibes"
    assert _errors(validator, report)


def test_model_profile_provenance_is_an_enum(validator):
    report = _report()
    report["model_profiles"]["claude-sonnet-4"]["provenance"] = "vibes"
    assert _errors(validator, report)


def test_tornado_matches_the_engines_current_output(validator):
    """A3 (the tornado rework) is DEFERRED, so the contract pins the shape the
    engine emits today: {assumption, variance, variance_share}. Renaming or
    adding rank/normalized_share is a schema change, not a free upgrade."""
    report = _report()
    report["tornado"] = [{"assumption": "runs_per_day", "variance": 1.0, "rank": 1}]
    assert _errors(validator, report)


def test_trials_must_be_a_positive_integer(validator):
    for bad in (0, -1, 1.5):
        report = _report()
        report["trials"] = bad
        assert _errors(validator, report), f"trials={bad!r} must be rejected"


def test_schema_version_must_be_semver(validator):
    report = _report()
    report["schema_version"] = "one"
    assert _errors(validator, report)


def test_every_problem_is_reported_not_just_the_first(validator):
    """D4 mirrors this schema and must surface all errors; a schema that
    short-circuits would make that impossible to test over there."""
    report = _report()
    del report["rollup"]
    del report["limitations"]
    assert len(_errors(validator, report)) >= 2


def test_unknown_node_keys_are_rejected(validator):
    report = _report()
    report["rollup"]["surprise"] = True
    assert _errors(validator, report)


def test_copy_is_not_shared_between_cases():
    """Guard against the fixture builders aliasing shared mutable state, which
    would make the rejection tests above pass for the wrong reason."""
    a, b = _report(), _report()
    a["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"]["output"]["p50"] = 99.0
    assert b["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"]["output"]["p50"] == 1.0
    assert copy.deepcopy(b) == b
