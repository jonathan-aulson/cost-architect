"""Wrap a raw simulation in the estimate report contract.

``simulate()`` returns percentiles, event rates, and a tornado. That is not
enough for anyone downstream to act on, because it says nothing about where the
numbers came from. The report envelope adds the three things a reader needs
before they are allowed to believe a P80:

* **assumptions**, shown before the numbers, each tagged with who chose it;
* **provenance** -- how much of this estimate rests on a hand-authored guess
  rather than on fitted telemetry, weighted by how much each archetype actually
  contributes rather than by how many archetypes there are; and
* **limitations** -- what the engine structurally cannot tell you.

The schema in ``schemas/estimate_report.schema.json`` is the authority on the
shape; this module produces documents that satisfy it. Note in particular that
the schema forbids unknown keys at every level, which is how the no-currency
invariant is enforced -- so adding a field here without adding it there will
correctly fail validation rather than silently ship.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0.0"

TOKEN_CLASSES = (
    "input_uncached",
    "input_cache_write",
    "input_cache_read",
    "output",
    "output_reasoning",
)

# Required verbatim in every report. After a period total became the SUM of N
# independent runs, per-run noise averages out -- and the archetype's own FIT
# uncertainty averages out with it, which is wrong: being unsure about a
# parameter does not get better by running more times. The engine has no
# representation of parameter-estimation uncertainty, so it discloses the gap
# instead of pretending to have modelled it.
EPISTEMIC_UNCERTAINTY_LIMITATION = (
    "Period-level percentiles reflect run-to-run variation only. The engine does not "
    "model uncertainty in the fitted archetype parameters themselves, so a period P80 "
    "is tighter than our confidence justifies -- most of all for a seeded archetype."
)

TORNADO_LIMITATION = (
    "The tornado is a one-at-a-time variance decomposition: it ranks what drives the "
    "RANGE of the estimate, not what drives its LEVEL. A lever such as cache hit rate "
    "moves the level substantially while contributing little variance, and the shares "
    "do not sum to the total variance, so unlisted variation is not zero."
)

SEEDED_ARCHETYPE_LIMITATION = (
    "Some of this estimate rests on seeded archetypes -- hand-authored priors written "
    "before any telemetry existed. Their distributions are informed guesses, not fits; "
    "see provenance.archetypes for which ones and how much they contribute."
)

# Weakest stamp wins when rolling per-field provenance up to one profile-level
# verdict: a profile with one seeded field is a seeded profile.
_PROVENANCE_WEAKEST_FIRST = ("seeded", "inferred", "published")


def _clamp_unit(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _weighted_total(entry: Mapping[str, Any], weights: Mapping[str, float]) -> float:
    """Cost-weighted P50 for one model at one node.

    P50s of different token classes are not additive in a strict statistical
    sense; this is a weighting heuristic for apportioning "how much of the
    estimate is this", not a reported quantity.
    """
    percentiles = entry["percentiles"]
    return float(sum(weights[cls] * percentiles[cls]["p50"] for cls in TOKEN_CLASSES))


def _profile_provenance(profile: Mapping[str, Any]) -> str:
    stamps = set(profile["field_provenance"].values())
    for level in _PROVENANCE_WEAKEST_FIRST:
        if level in stamps:
            return level
    return "seeded"


def build_report(
    simulation: Mapping[str, Any],
    archetype_docs: Mapping[str, Mapping[str, Any]],
    model_profiles: Mapping[str, Mapping[str, Any]],
    assumptions: Sequence[Mapping[str, Any]],
    *,
    estimate_id: str | None = None,
    generated_at: str,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build a schema-valid estimate report.

    ``simulation`` is ``simulate()``'s output. It may additionally carry a
    ``"per_run"`` key holding the rollup node of a second simulation run at a
    volume of one; ``engine/cli.py`` supplies it. Doing it that way keeps this
    function's signature stable and keeps ``simulate()`` unaware of the report.

    ``archetype_docs`` maps an archetype NAME to its parsed YAML document. Task
    node ids are ``"<archetype>@<model_id>"``, which is how each node is
    attributed back to the archetype it came from -- and why two models
    compared on one archetype produce two nodes and one provenance entry
    instead of silently collapsing into one node.
    """
    rollup = simulation["rollup"]
    nodes = simulation.get("nodes") or {}

    missing_profiles = sorted(set(rollup["by_model"]) - set(model_profiles))
    if missing_profiles:
        raise ValueError(f"No model profile supplied for: {missing_profiles}")

    weights_by_model = {
        model_id: model_profiles[model_id]["token_weights"] for model_id in rollup["by_model"]
    }

    # --- which model's weights does the top-level token_weights report? ---
    model_totals = {
        model_id: _weighted_total(entry, weights_by_model[model_id])
        for model_id, entry in rollup["by_model"].items()
    }
    reference_model = max(sorted(model_totals), key=lambda m: model_totals[m])
    reference_weights = dict(weights_by_model[reference_model])
    weights_disagree = any(
        dict(w) != reference_weights for w in weights_by_model.values()
    )

    # --- apportion the estimate across archetypes, by weight not by count ---
    contribution: dict[str, float] = {name: 0.0 for name in archetype_docs}
    for node in nodes.values():
        if node.get("node_type") != "task":
            continue
        archetype = str(node["node_id"]).rsplit("@", 1)[0]
        if archetype not in archetype_docs:
            raise ValueError(
                f"Task node {node['node_id']!r} maps to archetype {archetype!r}, which has "
                f"no document in archetype_docs (have: {sorted(archetype_docs)})"
            )
        for model_id, entry in node["by_model"].items():
            weights = model_profiles[model_id]["token_weights"]
            contribution[archetype] += _weighted_total(entry, weights)

    grand_total = sum(contribution.values())
    if grand_total > 0:
        shares = {name: value / grand_total for name, value in contribution.items()}
    elif archetype_docs:
        # A degenerate estimate (zero volume, say) still has to apportion
        # provenance honestly rather than divide by zero.
        shares = {name: 1.0 / len(archetype_docs) for name in archetype_docs}
    else:
        shares = {}

    archetype_entries = []
    seeded_share = 0.0
    calibrated_share = 0.0
    for name, doc in archetype_docs.items():
        provenance = doc.get("provenance", "seeded")
        if provenance not in ("seeded", "calibrated"):
            raise ValueError(f"Archetype {name!r} has unsupported provenance {provenance!r}")
        share = _clamp_unit(shares.get(name, 0.0))
        entry: dict[str, Any] = {
            "archetype": str(doc.get("archetype", name)),
            "provenance": provenance,
            "sample_size": int(doc.get("sample_size", 0)),
            "weighted_share": share,
        }
        if "drift" in doc:
            entry["drift"] = bool(doc["drift"])
        carried = doc.get("carried_forward")
        if carried:
            entry["carried_forward"] = [str(item) for item in carried]
        archetype_entries.append(entry)

        if provenance == "seeded":
            seeded_share += share
        else:
            calibrated_share += share

    archetype_entries.sort(key=lambda item: (-item["weighted_share"], item["archetype"]))

    # --- assumptions ---
    report_assumptions = [dict(item) for item in assumptions]
    report_assumptions.append(
        {
            "name": "token_weights_reference_model",
            "value": reference_model,
            "source": "model_profile",
            "note": (
                "Relative token weights reported at the top level come from this model's "
                "profile; it is the largest contributor to the estimate."
            ),
        }
    )

    # --- limitations ---
    limitations = [EPISTEMIC_UNCERTAINTY_LIMITATION, TORNADO_LIMITATION]
    if seeded_share > 0:
        limitations.append(SEEDED_ARCHETYPE_LIMITATION)
    if weights_disagree:
        limitations.append(
            "The models in this estimate do not share one set of relative token_weights. "
            f"The top-level token_weights are {reference_model}'s; compare token classes "
            "across models using each model's own profile instead."
        )

    report: dict[str, Any] = {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "trials": int(simulation["trials"]),
        "seed": int(simulation["seed"]),
        "token_weights": reference_weights,
        "assumptions": report_assumptions,
        "provenance": {
            "seeded_share": _clamp_unit(seeded_share),
            "calibrated_share": _clamp_unit(calibrated_share),
            "archetypes": archetype_entries,
        },
        "model_profiles": {
            model_id: {
                "family": str(model_profiles[model_id]["family"]),
                "provenance": _profile_provenance(model_profiles[model_id]),
            }
            for model_id in sorted(rollup["by_model"])
        },
        "rollup": rollup,
        "nodes": dict(nodes),
        "tornado": list(simulation.get("tornado") or []),
        "limitations": limitations,
    }
    if estimate_id is not None:
        report["estimate_id"] = estimate_id
    if simulation.get("per_run") is not None:
        report["per_run"] = simulation["per_run"]

    return report
