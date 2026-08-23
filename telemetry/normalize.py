"""Normalize vendor-native AI usage logs into the standard telemetry CSV
schema expected by ``refit/refit.py``.

Supported sources (``--source``):

- ``claude-code``: Claude Code / Anthropic Messages API-style JSONL, one
  JSON object per line, with a nested ``usage`` object using Anthropic's
  field names (``input_tokens``, ``cache_creation_input_tokens``,
  ``cache_read_input_tokens``, ``output_tokens``). Anthropic's
  ``input_tokens`` already excludes cached tokens, so it maps directly onto
  ``input_uncached``. Anthropic does NOT break thinking tokens out of
  ``output_tokens``, so ``reasoning`` is always null for this source.
- ``copilot-cli``: GitHub Copilot CLI / OpenAI-style JSONL, one JSON object
  per line, with a nested ``usage`` object using OpenAI's field names
  (``prompt_tokens``, ``completion_tokens``, ``prompt_tokens_details.
  cached_tokens``, ``completion_tokens_details.reasoning_tokens``). Unlike
  Anthropic, OpenAI's ``prompt_tokens``/``completion_tokens`` *include* the
  cached/reasoning subsets, so those subsets must be subtracted back out to
  get ``input_uncached``/``output``. OpenAI has no separate "cache write"
  concept, so ``cache_write`` is always null for this source.
- ``vscode``: a generic VS Code AI extension telemetry export, a flat CSV
  with camelCase columns (``promptTokens``, ``cachedPromptTokens``,
  ``responseTokens``, ...). Like Copilot CLI, ``promptTokens`` includes the
  cached subset. This source does not track cache writes or reasoning
  tokens, so both are null.

Every normalizer fills any standard column it cannot populate from the
vendor's native fields with a null (``None``/``NaN``), per
``refit.REQUIRED_COLUMNS``.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import pandas as pd

try:  # pragma: no cover - import shim for running as a standalone script
    from refit.refit import REQUIRED_COLUMNS
except ImportError:  # pragma: no cover
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from refit.refit import REQUIRED_COLUMNS


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _empty_row() -> dict[str, Any]:
    return {col: None for col in REQUIRED_COLUMNS}


def normalize_claude_code(path: str) -> pd.DataFrame:
    """Normalize Claude Code / Anthropic-style usage JSONL."""
    rows = []
    for record in _read_jsonl(path):
        usage = record.get("usage") or {}
        row = _empty_row()
        row["run_id"] = record.get("session_id")
        row["parent_run_id"] = None  # Claude Code sessions are not nested.
        row["archetype"] = record.get("workflow_tag")
        row["model_id"] = record.get("model")
        row["turn_index"] = record.get("turn_index")
        retry_of_message_id = record.get("retry_of_message_id")
        row["retry_of"] = record.get("turn_index") if retry_of_message_id else None
        row["input_uncached"] = usage.get("input_tokens")
        row["cache_write"] = usage.get("cache_creation_input_tokens")
        row["cache_read"] = usage.get("cache_read_input_tokens")
        # Decision D-B: `output` is the BASE output, excluding reasoning.
        # The Anthropic Messages API emits no separable thinking count --
        # there is no `thinking_tokens` field, and `output_tokens` cannot be
        # decomposed -- so reasoning is UNOBSERVABLE for this source and is
        # recorded as null. It must never be written as 0: that would assert
        # "this model never reasons" and let refit fit reasoning_multiplier
        # to a degenerate 1.0, stamping a data gap as a calibrated fact.
        # refit/refit.py carries the seeded reasoning prior forward instead.
        row["output"] = usage.get("output_tokens")
        row["reasoning"] = None
        row["tool_calls_count"] = record.get("tool_use_count")
        row["timestamp"] = record.get("created_at")
        rows.append(row)
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def normalize_copilot_cli(path: str) -> pd.DataFrame:
    """Normalize GitHub Copilot CLI / OpenAI-style usage JSONL."""
    rows = []
    for record in _read_jsonl(path):
        usage = record.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}

        prompt_tokens = usage.get("prompt_tokens")
        cached_tokens = prompt_details.get("cached_tokens")
        completion_tokens = usage.get("completion_tokens")
        reasoning_tokens = completion_details.get("reasoning_tokens")

        row = _empty_row()
        row["run_id"] = record.get("session_id")
        row["parent_run_id"] = None
        row["archetype"] = record.get("tag")
        row["model_id"] = record.get("model")
        row["turn_index"] = record.get("turn_index")
        retry_of_request_id = record.get("retry_of_request_id")
        row["retry_of"] = record.get("turn_index") if retry_of_request_id else None
        # OpenAI's prompt_tokens/completion_tokens already include the
        # cached/reasoning subsets, so back them out to isolate the
        # uncached input and non-reasoning output.
        if prompt_tokens is not None:
            row["input_uncached"] = prompt_tokens - (cached_tokens or 0)
        row["cache_write"] = None  # Not tracked by the OpenAI-style usage API.
        row["cache_read"] = cached_tokens
        if completion_tokens is not None:
            row["output"] = completion_tokens - (reasoning_tokens or 0)
        row["reasoning"] = reasoning_tokens
        row["tool_calls_count"] = record.get("tool_calls")
        row["timestamp"] = record.get("timestamp")
        rows.append(row)
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def normalize_vscode(path: str) -> pd.DataFrame:
    """Normalize a generic VS Code AI extension telemetry CSV export."""
    raw = pd.read_csv(path)
    rows = []
    for _, record in raw.iterrows():
        prompt_tokens = record.get("promptTokens")
        cached_tokens = record.get("cachedPromptTokens")
        response_tokens = record.get("responseTokens")

        row = _empty_row()
        row["run_id"] = record.get("conversationId")
        row["parent_run_id"] = None
        row["archetype"] = record.get("extensionTag") if pd.notna(record.get("extensionTag")) else None
        row["model_id"] = record.get("model")
        row["turn_index"] = record.get("turnIndex")
        retry_of_request_id = record.get("retryOfRequestId")
        row["retry_of"] = (
            record.get("turnIndex") if pd.notna(retry_of_request_id) and retry_of_request_id != "" else None
        )
        cached = cached_tokens if pd.notna(cached_tokens) else 0
        if pd.notna(prompt_tokens):
            row["input_uncached"] = prompt_tokens - cached
        row["cache_write"] = None  # Not tracked by this telemetry export.
        row["cache_read"] = cached_tokens if pd.notna(cached_tokens) else None
        row["output"] = response_tokens if pd.notna(response_tokens) else None
        row["reasoning"] = None  # Not tracked by this telemetry export.
        row["tool_calls_count"] = record.get("toolCallCount")
        row["timestamp"] = record.get("timestamp")
        rows.append(row)
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


NORMALIZERS = {
    "claude-code": normalize_claude_code,
    "copilot-cli": normalize_copilot_cli,
    "vscode": normalize_vscode,
}


def normalize(source: str, input_path: str) -> pd.DataFrame:
    """Normalize a vendor-native log file at ``input_path`` for ``source``
    into a DataFrame matching ``refit.REQUIRED_COLUMNS``."""
    try:
        normalizer = NORMALIZERS[source]
    except KeyError as exc:
        raise ValueError(f"Unknown source {source!r}. Supported: {sorted(NORMALIZERS)}") from exc
    return normalizer(input_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        choices=sorted(NORMALIZERS),
        help="Which vendor's native log format to parse.",
    )
    parser.add_argument("--input", required=True, help="Path to the vendor-native log file.")
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write the standardized CSV to (typically under telemetry/).",
    )
    args = parser.parse_args()

    df = normalize(args.source, args.input)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
