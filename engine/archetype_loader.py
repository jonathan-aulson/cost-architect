"""Bridges refit.py-schema archetype YAML files into simulate()'s task format.

refit.py (and the hand-seeded files in archetypes/) write one YAML file per
archetype with a nested ``fitted: {feature_name: {dist: ..., ...}, ...}``
schema. ``simulate()`` instead expects each task dict in a workload graph to
reference distribution specs directly under field names like
``turns_per_run``, ``first_turn_input``, etc. (see engine/sample_input.json).

Without this module there is no code path connecting a calibrated/seeded
archetype file back into an actual estimate -- the fitted distributions have
nowhere to be consumed. ``load_archetype_task_fields`` closes that gap by
reading a YAML file and returning the ``fitted`` mapping in the exact shape
``simulate()``'s ``_sample_factor``/``_resolve_spec`` already understand, so
callers can merge it directly into a task dict.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Mapping

import yaml

# Fields simulate.py's turn loop can consume directly from a task dict.
# tool_result_size is intentionally included even though first_turn_input
# takes over turn 0's input, because turns after the first still need it.
_KNOWN_TASK_FIELDS = frozenset(
    {
        "turns_per_run",
        "first_turn_input",
        "output_per_turn",
        "cache_hit_rate",
        "retry_rate",
        "tool_result_size",
        "reasoning_multiplier",
    }
)


def load_archetype_file(path: str | Path) -> Mapping[str, Any]:
    """Parse an archetype YAML file and return its raw top-level mapping."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping):
        raise ValueError(f"Archetype file {path!r} did not parse to a mapping")
    if "fitted" not in data:
        raise ValueError(f"Archetype file {path!r} is missing the required 'fitted' section")
    return data


def load_archetype_task_fields(path: str | Path, *, strict: bool = False) -> dict[str, Any]:
    """Return the ``fitted`` distribution specs from an archetype YAML file.

    The returned dict's keys (``turns_per_run``, ``first_turn_input``, etc.)
    can be merged straight into a workload-graph task dict; each value is
    already a ``{"dist": ..., ...}`` spec that ``_resolve_spec``/
    ``build_sampler`` in engine/simulate.py and engine/distributions.py
    understand natively -- no further translation is required.

    A fitted key outside ``_KNOWN_TASK_FIELDS`` is SKIPPED with a warning
    rather than raising. The calibration writer carries forward previously
    fitted keys that no longer have a fitter, so an archetype can legitimately
    hold a feature the engine has no field for; raising there would mean the
    moment an archetype accumulates enough history to carry something forward,
    it can no longer be loaded into an estimate at all (spec R10/N11). The key
    is dropped, not guessed at, and the warning names it so the gap is visible.

    ``strict=True`` restores the old raise, for callers that are validating an
    archetype file rather than trying to run an estimate from it.
    """
    data = load_archetype_file(path)
    fitted = data["fitted"]
    if not isinstance(fitted, Mapping):
        raise ValueError(f"Archetype file {path!r} has a non-mapping 'fitted' section")

    unknown = sorted(set(fitted) - _KNOWN_TASK_FIELDS)
    if unknown:
        message = (
            f"Archetype file {str(path)!r} has fitted fields unknown to simulate.py: "
            f"{unknown}"
        )
        if strict:
            raise ValueError(message)
        warnings.warn(f"{message}; skipping them", stacklevel=2)

    return {name: spec for name, spec in fitted.items() if name in _KNOWN_TASK_FIELDS}


def build_task_from_archetype(
    path: str | Path,
    task_id: str,
    presumed_model: str,
    *,
    system_tokens: Any = 0,
    tools_tokens: Any = 0,
    volume: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ready-to-use simulate() task dict from an archetype file.

    ``system_tokens``/``tools_tokens`` are not part of the calibrated
    ``fitted`` schema (they describe a fixed prompt/tool-schema overhead
    resent every turn, not something refit.py observes per run), so callers
    supply them explicitly; they default to 0 if the caller has no better
    estimate.

    ``volume`` is emitted verbatim as the task's ``volume`` block, which is
    the ONLY volume field ``simulate()`` reads (see
    ``_sample_level_multiplier``): any of ``runs_per_day``, ``active_users``,
    ``working_days``, each a literal number, a distribution spec, or an
    archetype reference.

    This function used to emit ``task_multiplier`` instead. ``simulate()``
    never read that key, so every caller that set it got a silent 1x --
    passing ``task_multiplier=99`` changed nothing (spec F5). The field is
    removed rather than aliased, so a stale caller fails loudly on the
    keyword instead of quietly estimating one run.
    """
    task = {
        "task_id": task_id,
        "presumed_model": presumed_model,
        "system_tokens": system_tokens,
        "tools_tokens": tools_tokens,
    }
    if volume is not None:
        task["volume"] = dict(volume)
    task.update(load_archetype_task_fields(path))
    return task
