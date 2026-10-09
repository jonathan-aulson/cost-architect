import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

REPO = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((REPO / "schemas" / "estimate_report.schema.json").read_text())


def run_wrapper(script: Path, payload: dict | str):
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    proc = subprocess.run(
        [sys.executable, str(script)], input=stdin, capture_output=True, text=True, cwd="/"
    )
    return proc.returncode, json.loads(proc.stdout)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle") / "b.zip"
    subprocess.run([sys.executable, str(REPO / "scripts" / "build_skill_bundle.py"), "--out", str(out)], check=True)
    root = out.parent / "x"
    zipfile.ZipFile(out).extractall(root)
    return root / "cost-architect-simulate" / "run_estimate.py"


def test_bundle_runs_standalone_and_emits_a_schema_valid_report(bundle):
    code, report = run_wrapper(
        bundle,
        {
            "estimate_id": "est-1",
            "tasks": [{"archetype": "chat_qa_light", "model_id": "claude-sonnet-4"}],
            "runs_per_day": 10,
            "active_users": 3,
            "working_days": 20,
            "trials": 300,
        },
    )
    assert code == 0
    assert report["estimate_id"] == "est-1"
    assert not list(Draft202012Validator(SCHEMA).iter_errors(report))


def test_catalog_lists_archetypes_and_models(bundle):
    code, cat = run_wrapper(bundle, {"action": "catalog"})
    assert code == 0
    assert {a["archetype"] for a in cat["archetypes"]} >= {"chat_qa_light", "doc_extraction_batch"}
    assert "claude-sonnet-4" in cat["models"] and "_families" not in cat["models"]


def test_inline_yaml_overrides_the_bundled_archetype(bundle):
    inline = (REPO / "archetypes" / "chat_qa_light.yaml").read_text().replace("sample_size: 0", "sample_size: 99")
    code, report = run_wrapper(
        bundle,
        {"tasks": [{"archetype": "chat_qa_light", "model_id": "claude-sonnet-4", "archetype_yaml": inline}], "trials": 100},
    )
    assert code == 0
    assert report["provenance"]["archetypes"][0]["sample_size"] == 99


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"tasks": []}, "non-empty"),
        ({"tasks": [{"archetype": "nope", "model_id": "claude-sonnet-4"}]}, "unknown archetype"),
        ({"tasks": [{"archetype": "../etc/passwd", "model_id": "x"}]}, "bare name"),
        ({"tasks": [{"archetype": "chat_qa_light", "model_id": "gpt-nope"}]}, "unknown model"),
        ({"tasks": [{"archetype": "chat_qa_light", "model_id": "claude-sonnet-4"}], "trials": 999999}, "trials"),
        ({"tasks": [{"archetype": "chat_qa_light", "model_id": "claude-sonnet-4"}], "runs_per_day": -1}, "positive"),
        ("not json", "valid JSON"),
    ],
)
def test_bad_input_returns_json_error_not_a_traceback(bundle, payload, needle):
    code, out = run_wrapper(bundle, payload)
    assert code != 0
    assert needle in out["error"]
