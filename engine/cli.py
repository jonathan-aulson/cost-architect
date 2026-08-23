"""The engine's callable entry point.

``simulate()`` was a library plus a stdin convenience block: nothing served it,
and producing an estimate meant hand-writing a workload graph JSON. This turns
one or more archetype files plus a volume into a schema-valid estimate report.

Usage::

    .venv/bin/python -m engine.cli \\
        --task archetypes/agentic_coding_medium_repo.yaml=claude-sonnet-4 \\
        --model-profiles model_profiles \\
        --runs-per-day 6 --active-users 4 --working-days 20 \\
        --trials 2000 --seed 42 --out report.json

This module and ``engine/model_profiles.py`` are the engine's I/O boundary;
``engine/simulate.py`` stays a pure function.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover - import shim for running as a standalone script
    from .archetype_loader import load_archetype_file, load_archetype_task_fields
    from .model_profiles import load_model_profiles
    from .report import build_report
    from .simulate import simulate
except ImportError:  # pragma: no cover
    from archetype_loader import load_archetype_file, load_archetype_task_fields
    from model_profiles import load_model_profiles
    from report import build_report
    from simulate import simulate

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUNS_PER_DAY = 1.0
DEFAULT_ACTIVE_USERS = 1.0
DEFAULT_WORKING_DAYS = 20.0
DEFAULT_SYSTEM_TOKENS = 0
DEFAULT_TOOLS_TOKENS = 0

# Fields a model profile contributes to the estimate, surfaced as assumptions so
# a reader sees them before the numbers.
_PROFILE_ASSUMPTION_FIELDS = (
    "context_window",
    "long_context_threshold",
    "reasoning_configured",
    "cache_write_ratio",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m engine.cli",
        description="Produce a Cost Architect estimate report from archetype files.",
    )
    parser.add_argument(
        "--task",
        action="append",
        metavar="PATH=MODEL_ID",
        help="An archetype YAML file and the model to presume for it. Repeatable.",
    )
    parser.add_argument(
        "--model-profiles",
        type=Path,
        default=REPO_ROOT / "model_profiles",
        help="Directory of committed model profiles.",
    )
    parser.add_argument("--org-id", default="org")
    parser.add_argument("--runs-per-day", type=float, default=None)
    parser.add_argument("--active-users", type=float, default=None)
    parser.add_argument("--working-days", type=float, default=None)
    parser.add_argument("--system-tokens", type=float, default=None)
    parser.add_argument("--tools-tokens", type=float, default=None)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimate-id", default=None)
    parser.add_argument(
        "--generated-at",
        default=None,
        help="ISO-8601 timestamp stamped on the report. Pass it to make a run reproducible.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write here instead of stdout.")
    return parser


def _parse_task(spec: str) -> tuple[Path, str]:
    path_text, sep, model_id = spec.partition("=")
    if not sep or not path_text or not model_id:
        raise ValueError(
            f"--task must be PATH=MODEL_ID (e.g. archetypes/chat_qa_light.yaml=claude-sonnet-4), "
            f"got {spec!r}"
        )
    return Path(path_text), model_id


def _resolved(value: Any, default: Any) -> tuple[Any, str]:
    """Return the effective value and whether the user or a default chose it."""
    if value is None:
        return default, "default"
    return value, "user"


def _graph(org_id: str, tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "org_id": org_id,
        "teams": [{"team_id": "all", "projects": [{"project_id": "all", "tasks": list(tasks)}]}],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.task:
        print("error: at least one --task PATH=MODEL_ID is required", file=sys.stderr)
        return 2

    try:
        specs = [_parse_task(spec) for spec in args.task]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        profiles = load_model_profiles(args.model_profiles)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: could not load model profiles: {exc}", file=sys.stderr)
        return 2

    unknown = sorted({model_id for _, model_id in specs if model_id not in profiles})
    if unknown:
        print(
            f"error: unknown model(s) {unknown}. Known models: {sorted(profiles)}",
            file=sys.stderr,
        )
        return 2

    runs_per_day, runs_source = _resolved(args.runs_per_day, DEFAULT_RUNS_PER_DAY)
    active_users, users_source = _resolved(args.active_users, DEFAULT_ACTIVE_USERS)
    working_days, days_source = _resolved(args.working_days, DEFAULT_WORKING_DAYS)
    system_tokens, system_source = _resolved(args.system_tokens, DEFAULT_SYSTEM_TOKENS)
    tools_tokens, tools_source = _resolved(args.tools_tokens, DEFAULT_TOOLS_TOKENS)

    volume = {
        "runs_per_day": runs_per_day,
        "active_users": active_users,
        "working_days": working_days,
    }

    assumptions: list[dict[str, Any]] = [
        {"name": "runs_per_day", "value": runs_per_day, "source": runs_source},
        {"name": "active_users", "value": active_users, "source": users_source},
        {"name": "working_days", "value": working_days, "source": days_source},
        {
            "name": "system_tokens",
            "value": system_tokens,
            "source": system_source,
            "note": "Fixed prompt overhead resent on every turn; not part of a fitted archetype.",
        },
        {
            "name": "tools_tokens",
            "value": tools_tokens,
            "source": tools_source,
            "note": "Fixed tool-schema overhead resent on every turn.",
        },
    ]

    tasks: list[dict[str, Any]] = []
    per_run_tasks: list[dict[str, Any]] = []
    archetype_docs: dict[str, Mapping[str, Any]] = {}

    for path, model_id in specs:
        try:
            doc = load_archetype_file(path)
            fields = load_archetype_task_fields(path)
        except (OSError, ValueError) as exc:
            print(f"error: could not load archetype {path}: {exc}", file=sys.stderr)
            return 2

        archetype = path.stem
        archetype_docs.setdefault(archetype, doc)

        # The model belongs in the task id. `path.stem` alone collides the
        # moment two models are compared on one archetype -- the graph then
        # holds two tasks with one id, one node overwrites the other, and a
        # model silently vanishes from the report.
        task_id = f"{archetype}@{model_id}"
        base = {
            "task_id": task_id,
            "presumed_model": model_id,
            "system_tokens": system_tokens,
            "tools_tokens": tools_tokens,
        }
        base.update(fields)

        tasks.append({**base, "volume": dict(volume)})
        per_run_tasks.append(
            {**base, "volume": {"runs_per_day": 1, "active_users": 1, "working_days": 1}}
        )

        assumptions.append(
            {
                "name": f"presumed_model:{task_id}",
                "value": model_id,
                "source": "user",
                "note": f"Archetype {path.name}",
            }
        )
        for field, spec in sorted(fields.items()):
            assumptions.append(
                {
                    "name": f"{archetype}.{field}",
                    "value": dict(spec) if isinstance(spec, Mapping) else spec,
                    "source": "archetype",
                    "note": f"{doc.get('provenance', 'seeded')} archetype {archetype}",
                }
            )

    for model_id in sorted({model_id for _, model_id in specs}):
        profile = profiles[model_id]
        for field in _PROFILE_ASSUMPTION_FIELDS:
            assumptions.append(
                {
                    "name": f"{model_id}.{field}",
                    "value": profile[field],
                    "source": "model_profile",
                    "note": f"provenance: {profile['field_provenance'][field]}",
                }
            )

    try:
        simulation = simulate(
            _graph(args.org_id, tasks), {}, profiles, trials=args.trials, seed=args.seed
        )
        per_run = simulate(
            _graph(args.org_id, per_run_tasks), {}, profiles, trials=args.trials, seed=args.seed
        )
    except (KeyError, ValueError) as exc:
        print(f"error: simulation failed: {exc}", file=sys.stderr)
        return 2

    simulation = {**simulation, "per_run": per_run["rollup"]}

    generated_at = args.generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    report = build_report(
        simulation,
        archetype_docs,
        profiles,
        assumptions,
        estimate_id=args.estimate_id,
        generated_at=generated_at,
    )

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
