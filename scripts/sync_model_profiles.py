#!/usr/bin/env python
"""Turn a saved Azure AI Foundry model-catalog export into model profiles.

Per decision D-F the authoritative list of models is the Azure AI Foundry
catalog, because most AI Accelerator customers run on a Foundry licence. Two
constraints shape this script:

**It never touches the network.** There is no Foundry credential today, so the
script reads a catalog export that somebody saved to disk. That also keeps the
repo free of an HTTP dependency and keeps the whole pipeline reproducible: the
input is a file you can commit and diff, and a test exercises it against a
recorded fixture. When a credential lands, fetch the catalog with whatever tool
already holds the credential (``az rest``, the portal's export button) and feed
the resulting JSON in here.

**It fills gaps from family defaults and says so.** A catalog row publishes an
id, a display name, and usually a context window. It does not publish how much
non-cached input a harness writes to cache, or how the token classes weigh
against each other. Those come from ``model_profiles/_families.yaml`` and are
stamped with that family's provenance, so the report can show which numbers are
published facts and which are guesses (decision D-G).

CAVEAT: the catalog's exact field names are UNVERIFIED -- no live export has
ever been seen. Every guess is isolated in ``FIELD_ALIASES`` below; check those
against a real export before trusting a synced profile.

Usage::

    .venv/bin/python scripts/sync_model_profiles.py \\
        --catalog-json path/to/foundry_catalog.json \\
        --output model_profiles
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.model_profiles import (  # noqa: E402
    PROVENANCE_REQUIRED_FIELDS,
    load_family_defaults,
    load_model_profiles,
)

# Every unverified assumption about the catalog's wire format lives here.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "model_id": ("name", "model_id", "modelId", "id"),
    "display_name": ("displayName", "display_name", "friendly_name", "friendlyName"),
    "context_window": (
        "maxInputTokens",
        "max_input_tokens",
        "maxContextLength",
        "contextWindow",
        "context_window",
    ),
    "publisher": ("publisher", "publisherName", "provider", "vendor"),
}

# Keys a catalog export might wrap its model list in.
LIST_KEYS = ("value", "models", "data", "items")

# Publisher string (lowercased) -> family in _families.yaml.
PUBLISHER_FAMILIES = {
    "anthropic": "claude",
    "openai": "gpt",
    "azure openai": "gpt",
    "meta": "llama",
    "mistral ai": "mistral",
    "mistral": "mistral",
    "microsoft": "phi",
}

# Model-id prefix -> family, used when the publisher is absent or unknown.
ID_PREFIX_FAMILIES = (
    ("claude", "claude"),
    ("gpt-", "gpt"),
    ("o1", "gpt"),
    ("o3", "gpt"),
    ("o4", "gpt"),
    ("llama", "llama"),
    ("meta-llama", "llama"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("ministral", "mistral"),
    ("phi-", "phi"),
)

# Cap on the long-context threshold relative to the window. Any fraction below
# 1.0 works; 0.75 keeps the threshold meaningfully inside the window so the
# event fires before overflow does rather than alongside it.
THRESHOLD_WINDOW_FRACTION = 0.75


class CatalogError(ValueError):
    """The catalog export could not be understood."""


def _first(row: Mapping[str, Any], field: str) -> Any:
    for alias in FIELD_ALIASES[field]:
        if row.get(alias) not in (None, ""):
            return row[alias]
    return None


def extract_models(catalog: Any) -> list[Mapping[str, Any]]:
    """Find the list of model rows inside a catalog export."""
    rows: Any = None
    if isinstance(catalog, list):
        rows = catalog
    elif isinstance(catalog, Mapping):
        for key in LIST_KEYS:
            if isinstance(catalog.get(key), list):
                rows = catalog[key]
                break
    if rows is None:
        raise CatalogError(
            "Could not find a model list in the catalog export. Expected a JSON array, "
            f"or an object with one of {list(LIST_KEYS)} holding one."
        )
    models = [row for row in rows if isinstance(row, Mapping)]
    if not models:
        raise CatalogError("The catalog export's model list is empty.")
    return models


def classify_family(model_id: str, publisher: str | None) -> str:
    if publisher:
        family = PUBLISHER_FAMILIES.get(str(publisher).strip().lower())
        if family:
            return family
    lowered = model_id.lower()
    for prefix, family in ID_PREFIX_FAMILIES:
        if lowered.startswith(prefix):
            return family
    return "unknown"


def build_profile(
    row: Mapping[str, Any],
    families: Mapping[str, Mapping[str, Any]],
    source: str,
    last_reviewed: str,
) -> dict[str, Any]:
    raw_id = _first(row, "model_id")
    if raw_id is None:
        raise CatalogError(f"A catalog row has no recognisable model id: {dict(row)!r}")
    # An ARM `id` is a full resource path; the model name is its last segment.
    model_id = str(raw_id).rsplit("/", 1)[-1]

    family = classify_family(model_id, _first(row, "publisher"))
    if family not in families:
        raise CatalogError(f"Family {family!r} is not defined in _families.yaml")
    defaults = dict(families[family]["defaults"])
    family_provenance = dict(families[family]["field_provenance"])

    provenance = {field: family_provenance[field] for field in PROVENANCE_REQUIRED_FIELDS}

    catalog_window = _first(row, "context_window")
    if catalog_window is None:
        context_window = int(defaults["context_window"])
    else:
        context_window = int(catalog_window)
        provenance["context_window"] = "published"

    # Clamp so the threshold stays STRICTLY below the window even for a model
    # whose window is smaller than the family's default threshold; otherwise
    # the long-context event can only fire on a turn that also overflows.
    threshold = min(int(defaults["long_context_threshold"]),
                    int(context_window * THRESHOLD_WINDOW_FRACTION))
    threshold = max(threshold, 0)
    if threshold >= context_window:
        threshold = context_window - 1

    display_name = _first(row, "display_name") or model_id

    return {
        "model_id": model_id,
        "display_name": str(display_name),
        "family": family,
        "source": source,
        "last_reviewed": last_reviewed,
        "context_window": context_window,
        "long_context_threshold": threshold,
        "reasoning_configured": bool(defaults["reasoning_configured"]),
        "cache_write_ratio": float(defaults["cache_write_ratio"]),
        "token_weights": dict(defaults["token_weights"]),
        "field_provenance": provenance,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog-json",
        required=True,
        type=Path,
        help="A SAVED Azure AI Foundry catalog export. This script never fetches it.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Directory to write profiles into.")
    parser.add_argument(
        "--families",
        type=Path,
        default=REPO_ROOT / "model_profiles",
        help="Directory holding _families.yaml (default: the repo's model_profiles/).",
    )
    parser.add_argument(
        "--last-reviewed",
        default=dt.date.today().isoformat(),
        help="Date stamped on every written profile (default: today).",
    )
    args = parser.parse_args(argv)

    try:
        catalog = json.loads(args.catalog_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: could not read the catalog export: {exc}", file=sys.stderr)
        return 2

    families = load_family_defaults(args.families)

    try:
        rows = extract_models(catalog)
        source = f"Azure AI Foundry catalog export {args.catalog_json.name}"
        profiles = [build_profile(row, families, source, args.last_reviewed) for row in rows]
    except CatalogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    for profile in profiles:
        path = args.output / f"{profile['model_id']}.yaml"
        path.write_text(yaml.safe_dump(profile, sort_keys=True), encoding="utf-8")

    # Re-load through the real loader: a profile this script writes must satisfy
    # the same rules a hand-authored one does, or the sync has shipped a file
    # that breaks every estimate using it.
    written = load_model_profiles(args.output)

    unknown = sorted(mid for mid, p in written.items() if p["family"] == "unknown")
    print(f"wrote {len(profiles)} profile(s) to {args.output}")
    if unknown:
        print(
            "warning: no family matched these models, so every field is stamped "
            f"'seeded' -- add a family entry for them in _families.yaml: {unknown}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
