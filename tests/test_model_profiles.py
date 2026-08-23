"""The Model Profile data product.

Before this module the only model profile anywhere in the repo was a literal
inside ``engine/sample_input.json`` and a test fixture, so no estimate could be
run for any model but the one hardcoded example. Profiles now live as committed
YAML that ``engine/`` reads offline, one file per model, each carrying
per-field provenance so the report can say exactly which numbers are published
facts and which are educated guesses.

The rejection rules matter more than the happy path: a profile whose
``long_context_threshold`` is not strictly below its ``context_window`` makes
the long-context event redundant with overflow, and a shipped profile that
violates the loader's own rule is the defect this suite exists to prevent.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from engine.model_profiles import (
    FIELD_PROVENANCE_VALUES,
    PROVENANCE_REQUIRED_FIELDS,
    REQUIRED_PROFILE_FIELDS,
    TOKEN_CLASSES,
    load_model_profiles,
)
from engine.simulate import simulate

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO_ROOT / "model_profiles"
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_model_profiles.py"


@pytest.fixture(scope="module")
def profiles():
    return load_model_profiles(PROFILE_DIR)


def _valid_profile(model_id="test-model"):
    return {
        "model_id": model_id,
        "display_name": "Test Model",
        "family": "claude",
        "source": "unit test",
        "last_reviewed": "2026-08-23",
        "context_window": 200000,
        "long_context_threshold": 150000,
        "reasoning_configured": True,
        "cache_write_ratio": 0.25,
        "token_weights": {
            "input_uncached": 1.0,
            "input_cache_write": 1.25,
            "input_cache_read": 0.1,
            "output": 5.0,
            "output_reasoning": 5.0,
        },
        "field_provenance": {field: "seeded" for field in PROVENANCE_REQUIRED_FIELDS},
    }


def _write(tmp_path, profile, filename=None):
    name = filename or f"{profile['model_id']}.yaml"
    (tmp_path / name).write_text(yaml.safe_dump(profile, sort_keys=True), encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------------
# The shipped snapshot
# --------------------------------------------------------------------------


def test_every_shipped_profile_loads_and_is_complete(profiles):
    assert profiles, "the shipped snapshot must not be empty"
    for model_id, profile in profiles.items():
        missing = REQUIRED_PROFILE_FIELDS - set(profile)
        assert not missing, f"{model_id} is missing {sorted(missing)}"
        assert profile["model_id"] == model_id


def test_every_model_id_referenced_in_the_repo_has_a_profile(profiles):
    """The real invariant. claude-sonnet-4 is named by archetype scope_tags and
    by engine/sample_input.json; claude-opus-4 by the business spec's worked
    example. A snapshot missing either breaks something that works today."""
    referenced = set()

    for path in sorted((REPO_ROOT / "archetypes").glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for tag in doc.get("scope_tags") or []:
            if isinstance(tag, str) and tag.startswith("model:"):
                referenced.add(tag.split(":", 1)[1])

    sample = json.loads((REPO_ROOT / "engine" / "sample_input.json").read_text(encoding="utf-8"))
    referenced.update(sample["model_profiles"])

    referenced.update({"claude-sonnet-4", "claude-opus-4"})

    missing = sorted(referenced - set(profiles))
    assert not missing, f"model ids referenced in-repo with no shipped profile: {missing}"


def test_shipped_profiles_obey_the_long_context_rule(profiles):
    """A threshold at or above the context window makes the long-context event
    redundant with overflow -- it can only fire on a turn that also overflows."""
    for model_id, profile in profiles.items():
        assert profile["long_context_threshold"] < profile["context_window"], model_id


def test_shipped_profiles_carry_full_field_provenance(profiles):
    for model_id, profile in profiles.items():
        provenance = profile["field_provenance"]
        assert set(provenance) == set(PROVENANCE_REQUIRED_FIELDS), model_id
        for field, value in provenance.items():
            assert value in FIELD_PROVENANCE_VALUES, f"{model_id}.{field} = {value!r}"


def test_shipped_profiles_carry_no_currency_amounts(profiles):
    """Token estimates only. A profile is allowed RELATIVE token weights and
    nothing that names money -- if a price ever lands here it will leak into
    every report built from it."""
    forbidden = ("usd", "dollar", "price", "cost", "$", "per_1m", "per_mtok", "rate_card")

    def walk(value, trail):
        if isinstance(value, dict):
            for key, sub in value.items():
                assert not any(f in str(key).lower() for f in forbidden), f"{trail}.{key}"
                walk(sub, f"{trail}.{key}")
        elif isinstance(value, list):
            for i, sub in enumerate(value):
                walk(sub, f"{trail}[{i}]")
        elif isinstance(value, str):
            assert not any(f in value.lower() for f in forbidden), f"{trail} = {value!r}"

    for model_id, profile in profiles.items():
        walk(profile, model_id)

    families = yaml.safe_load((PROFILE_DIR / "_families.yaml").read_text(encoding="utf-8"))
    walk(families, "_families")


def test_token_weights_are_relative_with_input_pinned_at_one(profiles):
    """Weights are ratios against uncached input, so the anchor is 1.0. If it
    ever drifts, someone has started encoding an absolute rate."""
    for model_id, profile in profiles.items():
        assert profile["token_weights"]["input_uncached"] == 1.0, model_id
        assert set(profile["token_weights"]) == set(TOKEN_CLASSES), model_id


def test_a_shipped_profile_drives_a_simulation(profiles):
    from engine.archetype_loader import load_archetype_task_fields

    task = {
        "task_id": "t1",
        "presumed_model": "claude-sonnet-4",
        "system_tokens": 500,
        "tools_tokens": 200,
        "volume": {"runs_per_day": 3, "working_days": 20},
    }
    task.update(load_archetype_task_fields(REPO_ROOT / "archetypes/agentic_coding_medium_repo.yaml"))
    graph = {
        "org_id": "o",
        "teams": [{"team_id": "t", "projects": [{"project_id": "p", "tasks": [task]}]}],
    }

    result = simulate(graph, {}, profiles, trials=200, seed=5)
    p = result["rollup"]["by_model"]["claude-sonnet-4"]["percentiles"]["input_uncached"]
    assert p["p50"] > 0
    assert p["p95"] >= p["p80"] >= p["p50"]


def test_private_files_are_not_loaded_as_profiles(profiles):
    """_families.yaml sits in the same directory and is not a model."""
    assert "_families" not in profiles
    assert not any(model_id.startswith("_") for model_id in profiles)


# --------------------------------------------------------------------------
# Rejection rules
# --------------------------------------------------------------------------


def test_rejects_model_id_disagreeing_with_filename(tmp_path):
    _write(tmp_path, _valid_profile("claude-x"), filename="claude-y.yaml")
    with pytest.raises(ValueError, match="model_id"):
        load_model_profiles(tmp_path)


def test_rejects_a_missing_required_field(tmp_path):
    for field in sorted(REQUIRED_PROFILE_FIELDS):
        directory = tmp_path / f"missing_{field}"
        directory.mkdir()
        profile = _valid_profile()
        del profile[field]
        _write(directory, profile, filename="test-model.yaml")
        with pytest.raises(ValueError, match="missing"):
            load_model_profiles(directory)


def test_rejects_token_weights_that_are_not_exactly_the_five_classes(tmp_path):
    short = tmp_path / "short"
    short.mkdir()
    profile = _valid_profile()
    del profile["token_weights"]["output_reasoning"]
    _write(short, profile)
    with pytest.raises(ValueError, match="token_weights"):
        load_model_profiles(short)

    extra = tmp_path / "extra"
    extra.mkdir()
    profile = _valid_profile()
    profile["token_weights"]["input_freeform"] = 1.0
    _write(extra, profile)
    with pytest.raises(ValueError, match="token_weights"):
        load_model_profiles(extra)


def test_rejects_a_field_provenance_value_outside_the_enum(tmp_path):
    profile = _valid_profile()
    profile["field_provenance"]["cache_write_ratio"] = "vibes"
    _write(tmp_path, profile)
    with pytest.raises(ValueError, match="field_provenance"):
        load_model_profiles(tmp_path)


def test_rejects_incomplete_field_provenance(tmp_path):
    profile = _valid_profile()
    del profile["field_provenance"]["context_window"]
    _write(tmp_path, profile)
    with pytest.raises(ValueError, match="field_provenance"):
        load_model_profiles(tmp_path)


@pytest.mark.parametrize("threshold", [200000, 250000])
def test_rejects_a_threshold_not_strictly_below_the_context_window(tmp_path, threshold):
    profile = _valid_profile()
    profile["context_window"] = 200000
    profile["long_context_threshold"] = threshold
    _write(tmp_path, profile)
    with pytest.raises(ValueError, match="long_context_threshold"):
        load_model_profiles(tmp_path)


def test_rejects_a_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_profiles(tmp_path / "nope")


def test_accepts_a_threshold_one_token_below_the_window(tmp_path):
    profile = _valid_profile()
    profile["context_window"] = 200000
    profile["long_context_threshold"] = 199999
    _write(tmp_path, profile)
    assert load_model_profiles(tmp_path)["test-model"]["long_context_threshold"] == 199999


# --------------------------------------------------------------------------
# The sync script
# --------------------------------------------------------------------------


def _run_sync(catalog, out_dir):
    return subprocess.run(
        [
            sys.executable,
            str(SYNC_SCRIPT),
            "--catalog-json",
            str(catalog),
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def test_sync_maps_a_recorded_catalog_onto_family_defaults(tmp_path):
    """No Azure AI Foundry credential exists, so the script reads a SAVED
    catalog export. It must map what the catalog knows onto family defaults for
    what it does not, and everything it writes must satisfy the loader."""
    catalog = REPO_ROOT / "tests" / "fixtures" / "foundry_catalog_sample.json"
    out = tmp_path / "out"
    result = _run_sync(catalog, out)
    assert result.returncode == 0, result.stderr

    written = load_model_profiles(out)
    assert "claude-sonnet-4-6" in written
    assert "gpt-4o" in written

    claude = written["claude-sonnet-4-6"]
    assert claude["family"] == "claude"
    # Supplied by the catalog -> published; absent from it -> family default.
    assert claude["context_window"] == 1_000_000
    assert claude["field_provenance"]["context_window"] == "published"
    assert claude["cache_write_ratio"] == 0.25
    assert claude["field_provenance"]["cache_write_ratio"] == "seeded"

    other = written["gpt-4o"]
    assert other["family"] == "gpt"
    assert other["token_weights"]["input_uncached"] == 1.0


def test_sync_keeps_the_threshold_below_a_small_context_window(tmp_path):
    """A catalog model with a context window smaller than the family's default
    threshold must still produce a profile the loader accepts."""
    catalog = tmp_path / "small.json"
    catalog.write_text(
        json.dumps({"value": [{"name": "claude-tiny", "maxInputTokens": 32000}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert _run_sync(catalog, out).returncode == 0

    profile = load_model_profiles(out)["claude-tiny"]
    assert profile["context_window"] == 32000
    assert profile["long_context_threshold"] < 32000
    assert profile["field_provenance"]["long_context_threshold"] == "inferred"


def test_sync_reports_an_unrecognised_family_rather_than_guessing(tmp_path):
    catalog = tmp_path / "weird.json"
    catalog.write_text(
        json.dumps({"value": [{"name": "acme-supermodel-9", "maxInputTokens": 100000}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    result = _run_sync(catalog, out)
    assert result.returncode == 0
    assert "acme-supermodel-9" in (result.stdout + result.stderr)

    profile = load_model_profiles(out)["acme-supermodel-9"]
    assert profile["family"] == "unknown"
    # Nothing about it is published, so nothing may claim to be.
    assert profile["field_provenance"]["token_weights"] == "seeded"


def test_sync_makes_no_network_calls(tmp_path):
    """There is no Foundry credential today and the script must not acquire an
    HTTP dependency to get one. An AST scan is the honest check: a mocked
    request would only prove the mock works."""
    tree = ast.parse(SYNC_SCRIPT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    networked = {"requests", "httpx", "urllib", "urllib3", "http", "socket", "aiohttp", "ftplib"}
    assert not (imported & networked), f"sync script imports {sorted(imported & networked)}"

    declared = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "requests" not in declared and "httpx" not in declared


def test_sync_refuses_a_catalog_it_cannot_parse(tmp_path):
    catalog = tmp_path / "bad.json"
    catalog.write_text(json.dumps({"unexpected": "shape"}), encoding="utf-8")
    result = _run_sync(catalog, tmp_path / "out")
    assert result.returncode != 0
    assert "catalog" in (result.stdout + result.stderr).lower()
