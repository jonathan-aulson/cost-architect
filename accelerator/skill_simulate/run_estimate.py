"""Accelerator skill entry point: run the real Monte Carlo engine from JSON on stdin.

The Accelerator's skill script sandbox runs this file. It exists because the
hosted Cost Architect persona otherwise has no way to reach ``engine/cli.py``:
the persona reasons in text, the engine needs a process. This wrapper is the
thin I/O layer; the engine itself stays a pure function.

Bundle layout (built by ``scripts/build_skill_bundle.py``)::

    run_estimate.py   <- this file
    engine/           <- copied from the repo
    archetypes/       <- copied from the repo (fallback if no inline YAML is passed)
    model_profiles/   <- copied from the repo

Input (one JSON object on stdin)::

    {"action": "catalog"}

    {"estimate_id": "est-123",
     "tasks": [{"archetype": "chat_qa_light",
                "model_id": "claude-sonnet-4",
                "archetype_yaml": "<optional full YAML text from the Data Product>"}],
     "runs_per_day": 6, "active_users": 4, "working_days": 20,
     "trials": 2000, "seed": 42}

Output: the schema-valid estimate report as JSON on stdout (exit 0), or
``{"error": "..."}`` on stdout with a non-zero exit code. Never a traceback.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DEFAULT_TRIALS = 2000
MAX_TRIALS = 10000


def _fail(message: str, code: int = 2) -> int:
    print(json.dumps({"error": message}))
    return code


def _catalog() -> dict:
    import yaml

    archetypes = []
    for path in sorted((ROOT / "archetypes").glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        archetypes.append(
            {
                "archetype": path.stem,
                "provenance": doc.get("provenance"),
                "sample_size": doc.get("sample_size"),
                "scope_tags": doc.get("scope_tags", []),
                "routing_assumption": " ".join(str(doc.get("routing_assumption", "")).split()),
            }
        )
    models = sorted(
        p.stem for p in (ROOT / "model_profiles").glob("*.yaml") if not p.name.startswith("_")
    )
    return {"archetypes": archetypes, "models": models}


def _num(payload: dict, key: str):
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{key} must be a positive number, got {value!r}")
    return float(value)


def run(payload: dict) -> int:
    if payload.get("action") == "catalog":
        print(json.dumps(_catalog()))
        return 0

    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return _fail("tasks must be a non-empty list of {archetype, model_id}")

    try:
        trials = int(payload.get("trials", DEFAULT_TRIALS))
        seed = int(payload.get("seed", 42))
        volume = {k: _num(payload, k) for k in ("runs_per_day", "active_users", "working_days")}
    except (TypeError, ValueError) as exc:
        return _fail(str(exc))
    if not 1 <= trials <= MAX_TRIALS:
        return _fail(f"trials must be between 1 and {MAX_TRIALS}")

    from engine.cli import main as cli_main

    with tempfile.TemporaryDirectory() as tmp:
        argv: list[str] = []
        for i, task in enumerate(tasks):
            archetype = str(task.get("archetype", "")).strip()
            model_id = str(task.get("model_id", "")).strip()
            if not archetype or not model_id:
                return _fail(f"tasks[{i}] needs both archetype and model_id")
            if "/" in archetype or "\\" in archetype or archetype.startswith("."):
                return _fail(f"tasks[{i}].archetype must be a bare name, got {archetype!r}")

            inline = task.get("archetype_yaml")
            if inline:
                # File stem becomes the archetype name inside the report.
                path = Path(tmp) / f"{archetype}.yaml"
                path.write_text(str(inline), encoding="utf-8")
            else:
                path = ROOT / "archetypes" / f"{archetype}.yaml"
                if not path.exists():
                    return _fail(
                        f"unknown archetype {archetype!r}; run {{\"action\": \"catalog\"}} for the list"
                    )
            argv += ["--task", f"{path}={model_id}"]

        argv += ["--model-profiles", str(ROOT / "model_profiles")]
        argv += ["--trials", str(trials), "--seed", str(seed)]
        for flag, key in (
            ("--runs-per-day", "runs_per_day"),
            ("--active-users", "active_users"),
            ("--working-days", "working_days"),
        ):
            if volume[key] is not None:
                argv += [flag, str(volume[key])]
        if payload.get("estimate_id"):
            argv += ["--estimate-id", str(payload["estimate_id"])]

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(argv)

    if code != 0:
        return _fail(err.getvalue().strip() or "engine failed", code or 2)
    sys.stdout.write(out.getvalue())
    return 0


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError as exc:
        return _fail(f"stdin is not valid JSON: {exc}")
    if not isinstance(payload, dict):
        return _fail("stdin must be a JSON object")
    try:
        return run(payload)
    except Exception as exc:  # the sandbox should always get JSON back
        return _fail(f"{type(exc).__name__}: {exc}", 1)


if __name__ == "__main__":
    raise SystemExit(main())
