"""Load the committed Model Profile data product.

A model profile answers the questions the Monte Carlo engine has to ask about
whichever model a task presumes: how big is the context window, when does the
long-context regime start, does the model reason, how much non-cached input
gets written to cache, and how do the five token classes weigh against one
another. Before this module existed the only profile in the repo was a literal
inside ``engine/sample_input.json``, so an estimate could only ever be produced
for that one hardcoded model.

Two things about this file are deliberate.

**It does I/O, and that is allowed.** ``engine/simulate.py`` stays pure; this
module, ``engine/cli.py``, and ``scripts/`` are the declared I/O boundary. The
engine reads committed YAML rather than calling a catalog API, so a simulation
is offline, deterministic, and reviewable in a diff.

**Nothing here is a price.** ``token_weights`` are RELATIVE weights against
uncached input, which is pinned at 1.0. They exist so a report can say "output
is worth five uncached-input tokens", never "output costs $X". Currency amounts
are forbidden throughout the report contract (see
``schemas/estimate_report.schema.json``) and a profile is the most tempting
place to smuggle one in.

Provenance
----------
Per D-G, a profile may be assembled from family defaults when the catalog does
not publish a value, so every estimate-bearing field carries its own provenance
stamp -- ``published`` (a documented fact), ``inferred`` (derived from one), or
``seeded`` (an educated guess). The report surfaces these so the Calibration
Judge can see exactly which numbers are guesses. Identity and bookkeeping
fields (``model_id``, ``display_name``, ``family``, ``source``,
``last_reviewed``) carry no stamp: they are not estimates, and ``source`` plus
``last_reviewed`` already say where the row came from and when it was checked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)

REQUIRED_PROFILE_FIELDS = frozenset(
    {
        "model_id",
        "display_name",
        "family",
        "source",
        "last_reviewed",
        "context_window",
        "long_context_threshold",
        "reasoning_configured",
        "cache_write_ratio",
        "token_weights",
        "field_provenance",
    }
)

# The estimate-bearing fields. Every one of these must be stamped, because
# every one of them can be a guess that changes the answer.
PROVENANCE_REQUIRED_FIELDS = frozenset(
    {
        "context_window",
        "long_context_threshold",
        "reasoning_configured",
        "cache_write_ratio",
        "token_weights",
    }
)

FIELD_PROVENANCE_VALUES = frozenset({"published", "inferred", "seeded"})

FAMILY_DEFAULTS_FILENAME = "_families.yaml"


def _validate(profile: Mapping[str, Any], model_id: str, where: str) -> None:
    missing = REQUIRED_PROFILE_FIELDS - set(profile)
    if missing:
        raise ValueError(f"Model profile {where} is missing required fields: {sorted(missing)}")

    if profile["model_id"] != model_id:
        raise ValueError(
            f"Model profile {where} declares model_id {profile['model_id']!r} but its "
            f"filename says {model_id!r}. The filename is the key callers use, so a "
            f"disagreement silently loads the wrong profile."
        )

    weights = profile["token_weights"]
    if not isinstance(weights, Mapping) or set(weights) != set(TOKEN_CLASSES):
        raise ValueError(
            f"Model profile {where} token_weights keys must be exactly {sorted(TOKEN_CLASSES)}, "
            f"got {sorted(weights) if isinstance(weights, Mapping) else type(weights).__name__}"
        )

    provenance = profile["field_provenance"]
    if not isinstance(provenance, Mapping) or set(provenance) != set(PROVENANCE_REQUIRED_FIELDS):
        raise ValueError(
            f"Model profile {where} field_provenance must stamp exactly "
            f"{sorted(PROVENANCE_REQUIRED_FIELDS)}, got "
            f"{sorted(provenance) if isinstance(provenance, Mapping) else type(provenance).__name__}"
        )
    for field, value in provenance.items():
        if value not in FIELD_PROVENANCE_VALUES:
            raise ValueError(
                f"Model profile {where} field_provenance[{field!r}] is {value!r}, "
                f"not one of {sorted(FIELD_PROVENANCE_VALUES)}"
            )

    # A threshold at or above the window can only be crossed on a turn that
    # also overflows, which makes the long-context event rate a duplicate of
    # the overflow rate and hides the regime it was added to detect.
    if profile["long_context_threshold"] >= profile["context_window"]:
        raise ValueError(
            f"Model profile {where} has long_context_threshold "
            f"{profile['long_context_threshold']} >= context_window "
            f"{profile['context_window']}; the threshold must be strictly lower or the "
            f"long-context event is redundant with overflow."
        )


def load_model_profiles(directory: str | Path) -> dict[str, dict]:
    """Load every model profile in ``directory``, keyed by model id.

    Files whose name begins with ``_`` are skipped: they hold shared data such
    as the family defaults, not a model. Every profile is validated on the way
    in, so a caller that gets a dict back has profiles it can trust.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Model profile directory not found: {directory}")

    profiles: dict[str, dict] = {}
    for path in sorted(directory.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Model profile {path.name} did not parse to a mapping")
        model_id = path.stem
        _validate(data, model_id, path.name)
        profiles[model_id] = dict(data)

    return profiles


def load_family_defaults(directory: str | Path) -> dict[str, dict]:
    """Load ``_families.yaml``: family -> {defaults, field_provenance}.

    Used by ``scripts/sync_model_profiles.py`` to fill in whatever a catalog
    export does not publish, and to record that the value came from the family
    rather than from the model.
    """
    path = Path(directory) / FAMILY_DEFAULTS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Family defaults not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"{path} did not parse to a non-empty mapping")
    return {name: dict(entry) for name, entry in data.items()}
