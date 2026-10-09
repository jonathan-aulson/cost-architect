---
name: cost-architect-simulate
description: Runs the Cost Architect Monte Carlo token-usage simulation and returns a schema-valid estimate report (P50/P80/P95 per token class and model). Use for any token_estimate request. Reports token counts only, never currency.
---

# Cost Architect: Simulate

Runs `run_estimate.py`, which executes the real Monte Carlo engine. Never
calculate percentiles yourself and never edit the numbers it returns.

## Steps

1. Optional: run the script with `{"action": "catalog"}` to list the bundled
   archetypes (with their `routing_assumption`) and the model ids that have a
   profile.
2. Choose the archetype(s) and a model id from that catalog.
3. Run the script with one JSON object on stdin:

```json
{
  "estimate_id": "<echo the request's estimate_id>",
  "tasks": [
    {"archetype": "agentic_coding_medium_repo", "model_id": "claude-sonnet-4"}
  ],
  "runs_per_day": 6,
  "active_users": 4,
  "working_days": 20,
  "trials": 2000,
  "seed": 42
}
```

4. If you hold a newer copy of an archetype from the Archetype Library Data
   Product, pass its full YAML text as `archetype_yaml` on that task. It
   replaces the bundled copy for this run.
5. The script prints the full report JSON. Return it unchanged.

## Rules

- Omit `runs_per_day`, `active_users`, `working_days` when the requester did
  not supply them; the engine applies its own defaults and records them as
  `source: "default"` assumptions.
- `trials` between 1 and 10000. Use 2000 unless asked otherwise.
- On `{"error": ...}`, do not retry with invented values. Report the error.
