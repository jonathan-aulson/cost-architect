# Harvesting telemetry

`refit/refit.py` calibrates archetype distributions from CSV files in this
directory (`telemetry/`). Every CSV must use the **standard schema**:

| column             | type            | meaning                                                                 |
|--------------------|-----------------|--------------------------------------------------------------------------|
| `run_id`           | string          | Groups turns/calls into one run (session/conversation).                  |
| `parent_run_id`    | string or null  | Parent run, if this run was spawned as a sub-agent. Usually null.        |
| `archetype`        | string          | Archetype/workload tag this run belongs to (e.g. `agentic_coding_medium_repo`). |
| `model_id`         | string          | The model used for this turn.                                            |
| `turn_index`       | int             | 0-based turn/call index within the run.                                  |
| `retry_of`         | int or null     | Set (usually to the retried turn's `turn_index`) if this row is a retry; null for an original turn. |
| `input_uncached`   | number          | Input tokens for this turn that were neither read from nor written to cache. |
| `cache_write`      | number or null  | Input tokens newly written to cache this turn.                           |
| `cache_read`       | number or null  | Input tokens served from cache this turn.                                |
| `output`           | number          | **Base** output tokens for this turn, **excluding** any reasoning tokens. |
| `reasoning`        | number or null  | Reasoning/thinking tokens, **in addition to** `output`. Null -- never 0 -- when the source cannot observe them. |
| `tool_calls_count` | int or null     | Number of tool calls made during this turn.                              |
| `timestamp`        | ISO-8601 string | When the call completed (used for the 90-day recency window and drift detection). |

> **Reasoning convention (decision D-B).** `output` and `reasoning` are
> disjoint: the total tokens a turn produced is `output + reasoning`.
> `engine/simulate.py` treats the fitted `output_per_turn` as the
> pre-reasoning base and multiplies it by `reasoning_multiplier`, so an
> `output` column that already included reasoning would bill it twice.
> When a source cannot separate reasoning from its output total, `reasoning`
> must be **null**, not `0`. A `0` asserts "this model never reasons", which
> lets the refit fit `reasoning_multiplier` to a degenerate 1.0 and stamp a
> data gap as a calibrated fact; a null makes the refit carry the seeded
> prior forward instead.

You do not need to hand-build this schema. Export each vendor's native logs
and run them through `telemetry/normalize.py`, which fills in any column a
vendor doesn't track with a null and writes a ready-to-use CSV directly into
this folder.

## Work context and account attribution

Token telemetry by itself tells you **how many tokens** were used, but not
which story or which Copilot account the developer intended to use. To keep
those concerns separate, the recommended architecture writes a second
sidecar file for **work context**:

| column | meaning |
|---|---|
| `run_id` | The same run/session id used by the token CSV. |
| `turn_index` | The same 0-based turn/call index used by the token CSV. |
| `workspace_uri` | The VS Code workspace or folder that was active. |
| `project_id` | The project/workstream slug (for example `vna-texas`). |
| `work_item_id` | The issue/story/task identifier. |
| `expected_account` | The GitHub account the workspace expects Copilot to use. |
| `observed_account` | The Copilot account actually observed in telemetry, when available. |
| `account_policy` | `match`, `mismatch`, or `unknown`. |

A local VS Code extension or a small MCP helper can write this JSONL stream
whenever a developer starts a run, switches work items, or changes Copilot
accounts. Normalize it with:

```sh
python telemetry/context.py \
  --input /path/to/work_context.jsonl \
  --output telemetry/work_context_$(date +%Y%m%d).csv
```

Then join it back to token telemetry by `run_id` + `turn_index` for
analysis. The token CSV stays the source of truth for refit; the context
sidecar is the attribution layer that explains *which work* and *which
account* the tokens belong to.

## 1. Claude Code

Claude Code (and any direct use of the Anthropic Messages API) can log each
API call's `usage` block, which already reports `input_tokens` (excluding
anything cached), `cache_creation_input_tokens`, `cache_read_input_tokens`,
and `output_tokens`.

1. Export or tail your Claude Code session logs (or your own wrapper's
   request/response logging) as **JSON Lines**, one JSON object per API
   call, with at least: `session_id`, `message_id`, `retry_of_message_id`
   (null unless this call retried an earlier one), `model`, `turn_index`,
   `workflow_tag` (your archetype label), `tool_use_count`, `usage`
   (`input_tokens`, `cache_creation_input_tokens`,
   `cache_read_input_tokens`, `output_tokens`), and `created_at`.

   The Anthropic Messages API does **not** break thinking tokens out of
   `output_tokens` and emits no `thinking_tokens` field, so `reasoning` is
   written as null for this source and `reasoning_multiplier` is carried
   forward from the archetype's prior rather than fitted.
2. Run:
   ```sh
   python telemetry/normalize.py \
     --source claude-code \
     --input /path/to/claude_code_export.jsonl \
     --output telemetry/claude_code_$(date +%Y%m%d).csv
   ```
3. Confirm the row count printed matches your export, and spot-check the
   written CSV against the schema table above.

## 2. GitHub Copilot CLI

Copilot CLI style logs (and any OpenAI-compatible backend) report usage as
`prompt_tokens`/`completion_tokens`, where cached and reasoning tokens are
**subsets already counted inside those totals**
(`prompt_tokens_details.cached_tokens`,
`completion_tokens_details.reasoning_tokens`) rather than separate figures.
`normalize.py` backs these subsets out for you so `input_uncached` and
`output` never double-count cached/reasoning tokens -- `output` is the base
output, matching decision D-B. This source has no
"cache write" concept, so `cache_write` is always written as null.

1. Export your Copilot CLI (or OpenAI-compatible) request/response logs as
   **JSON Lines**, one object per call, with at least: `request_id`,
   `session_id`, `retry_of_request_id` (null unless a retry), `model`,
   `turn_index`, `tag` (your archetype label), `tool_calls`, `usage`
   (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.
   cached_tokens`, `completion_tokens_details.reasoning_tokens`), and
   `timestamp`.
2. Run:
   ```sh
   python telemetry/normalize.py \
     --source copilot-cli \
     --input /path/to/copilot_cli_export.jsonl \
     --output telemetry/copilot_cli_$(date +%Y%m%d).csv
   ```

## 3. VS Code AI extensions

Most VS Code AI chat/completions extensions (Copilot Chat and similar) can
export their telemetry as a flat CSV with camelCase columns. `normalize.py`
expects: `conversationId`, `requestId`, `parentRequestId`,
`retryOfRequestId`, `model`, `turnIndex`, `extensionTag` (your archetype
label), `toolCallCount`, `promptTokens`, `cachedPromptTokens`,
`responseTokens`, `timestamp`. As with Copilot CLI, `promptTokens` includes
the cached subset, which is backed out into `input_uncached`. This telemetry
does not track cache writes or reasoning tokens, so both are written as
null.

1. Export the extension's telemetry (via its built-in export command, or
   your organization's Application Insights/telemetry pipeline) to CSV with
   the columns above.
2. Run:
   ```sh
   python telemetry/normalize.py \
     --source vscode \
     --input /path/to/vscode_export.csv \
     --output telemetry/vscode_$(date +%Y%m%d).csv
   ```

## Tagging the archetype

Every row needs an `archetype` value so `refit.py` can group runs correctly.
If your vendor's native export has no tagging field, add one to your
export pipeline (e.g. a fixed value per harvest batch) before normalizing;
`normalize.py` currently reads it from `workflow_tag` (Claude Code), `tag`
(Copilot CLI), or `extensionTag` (VS Code).

## After harvesting

Once one or more normalized CSVs land in `telemetry/`, run the nightly
refit to (re)fit each archetype's distributions:

```sh
python refit/refit.py            # writes archetypes/<archetype>.yaml
python refit/refit.py --dry-run  # preview without writing
```

Archetypes with fewer than 30 runs in the trailing 90-day window are marked
`provenance: seeded` and keep their prior parameters; archetypes at or above
that floor are marked `provenance: calibrated` with freshly fitted
parameters, and flagged `drift: true` if the most recent 30 days no longer
matches the fitted distribution (KS test, p < 0.05).
