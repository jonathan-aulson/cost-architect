"""Normalize and join turn-level work context observations.

This module supports the architecture where Copilot/OpenTelemetry token
telemetry stays separate from work attribution. A local VS Code extension or
MCP helper can emit a small JSONL stream whenever the developer changes work
item, branch, or Copilot account; this module turns that stream into a CSV
sidecar and can join it back onto the token rows by ``run_id`` +
``turn_index``.

The sidecar is intentionally a separate file because the standard telemetry
CSV used by ``refit/refit.py`` is the source of truth for token counts. Work
context is additional metadata, not a replacement for the token ledger.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import pandas as pd

WORK_CONTEXT_COLUMNS = (
    "run_id",
    "turn_index",
    "timestamp",
    "workspace_uri",
    "project_id",
    "work_item_id",
    "work_item_title",
    "work_type",
    "branch",
    "expected_account",
    "observed_account",
    "account_source",
    "account_policy",
    "confidence",
    "source",
    "notes",
)


def _empty_row() -> dict[str, Any]:
    return {col: None for col in WORK_CONTEXT_COLUMNS}


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    row = _empty_row()
    row["run_id"] = record.get("run_id")
    row["turn_index"] = record.get("turn_index")
    row["timestamp"] = record.get("timestamp")
    row["workspace_uri"] = record.get("workspace_uri")
    row["project_id"] = record.get("project_id")
    row["work_item_id"] = record.get("work_item_id")
    row["work_item_title"] = record.get("work_item_title")
    row["work_type"] = record.get("work_type")
    row["branch"] = record.get("branch")
    row["expected_account"] = record.get("expected_account")
    row["observed_account"] = record.get("observed_account")
    row["account_source"] = record.get("account_source")
    row["account_policy"] = record.get("account_policy")
    row["confidence"] = record.get("confidence")
    row["source"] = record.get("source")
    row["notes"] = record.get("notes")
    return row


def normalize_context_events(path: str) -> pd.DataFrame:
    """Normalize local work-context observations from JSON Lines."""
    rows = [_normalize_record(record) for record in _read_jsonl(path)]
    return pd.DataFrame(rows, columns=list(WORK_CONTEXT_COLUMNS))


def load_context(path: str) -> pd.DataFrame:
    """Load a context sidecar from CSV or JSONL."""
    if path.endswith(".jsonl"):
        return normalize_context_events(path)
    raw = pd.read_csv(path)
    missing = set(WORK_CONTEXT_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Context CSV is missing required columns: {sorted(missing)}")
    return raw.loc[:, list(WORK_CONTEXT_COLUMNS)]


def dedupe_context(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest observation per run/turn pair.

    A VS Code extension or MCP helper may emit multiple updates for the same
    turn as the human switches branches or accounts. The latest observation is
    the one the caller most recently asserted, so it wins.
    """

    if df.empty:
        return df
    ordered = df.copy()
    ordered["turn_index"] = pd.to_numeric(ordered["turn_index"], errors="coerce").astype("Int64")
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True, errors="coerce", format="ISO8601")
    ordered = ordered.sort_values(["run_id", "turn_index", "timestamp"], kind="stable")
    return ordered.drop_duplicates(subset=["run_id", "turn_index"], keep="last").reset_index(drop=True)


def join_context(telemetry_df: pd.DataFrame, context_df: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest context observation to each telemetry row.

    The result keeps the original token telemetry columns and adds the context
    sidecar columns. Missing work context stays null rather than guessed.
    """

    if telemetry_df.empty:
        return telemetry_df.copy()
    if context_df.empty:
        return telemetry_df.copy()

    left = telemetry_df.copy()
    right = dedupe_context(context_df)
    left["turn_index"] = pd.to_numeric(left["turn_index"], errors="coerce").astype("Int64")
    merged = left.merge(right, how="left", on=["run_id", "turn_index"], suffixes=("", "_context"))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to the JSONL or CSV work-context sidecar.")
    parser.add_argument("--output", required=True, help="Path to write the normalized CSV to.")
    args = parser.parse_args()

    df = load_context(args.input)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
