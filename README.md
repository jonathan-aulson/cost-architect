# Cost Architect

This repository is the source of truth for the Cost Architect Monte Carlo engine
and the nightly archetype refit process.

## Structure

- `engine/` contains pure, network-free Monte Carlo simulation code.
- `refit/` fits archetype distributions from telemetry CSV files.
- `telemetry/` stores harvested telemetry as CSV.
- `archetypes/` stores fitted distributions as YAML.
- `tests/` contains the test suite.
- `.github/workflows/` contains automation, including the nightly refit workflow.

