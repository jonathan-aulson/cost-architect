import json
import os

import pandas as pd

from refit.refit import REQUIRED_COLUMNS
from telemetry.context import join_context, load_context, normalize_context_events


def _token_rows():
    return pd.DataFrame(
        [
            {
                "run_id": "run-1",
                "parent_run_id": None,
                "archetype": "agentic_coding_medium_repo",
                "model_id": "claude-sonnet-4",
                "turn_index": 0,
                "retry_of": None,
                "input_uncached": 10,
                "cache_write": None,
                "cache_read": None,
                "output": 20,
                "reasoning": None,
                "tool_calls_count": 1,
                "timestamp": "2026-10-17T03:00:00Z",
            },
            {
                "run_id": "run-1",
                "parent_run_id": None,
                "archetype": "agentic_coding_medium_repo",
                "model_id": "claude-sonnet-4",
                "turn_index": 1,
                "retry_of": None,
                "input_uncached": 11,
                "cache_write": None,
                "cache_read": None,
                "output": 21,
                "reasoning": None,
                "tool_calls_count": 1,
                "timestamp": "2026-10-17T03:05:00Z",
            },
        ],
        columns=list(REQUIRED_COLUMNS),
    )


def test_normalize_context_events_creates_the_expected_columns(tmp_path):
    path = tmp_path / "context.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "run_id": "run-1",
                        "turn_index": 0,
                        "timestamp": "2026-10-17T03:00:00Z",
                        "workspace_uri": "vscode://file/home/jonathan-aulson/projects/cost-architect",
                        "project_id": "vna-texas",
                        "work_item_id": "US-4821",
                        "work_item_title": "Fix patient intake form bug",
                        "work_type": "implementation",
                        "branch": "feature/us-4821",
                        "expected_account": "vna-copilot",
                        "observed_account": "allata-copilot",
                        "account_source": "telemetry.identity",
                        "account_policy": "mismatch",
                        "confidence": 0.95,
                        "source": "vscode-extension",
                        "notes": "user switched to the wrong account mid-session",
                    }
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = normalize_context_events(str(path))

    assert list(df.columns) == [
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
    ]
    assert df.iloc[0]["account_policy"] == "mismatch"
    assert df.iloc[0]["observed_account"] == "allata-copilot"


def test_load_context_accepts_csv(tmp_path):
    csv = tmp_path / "context.csv"
    pd.DataFrame(
        [
            {
                "run_id": "run-1",
                "turn_index": 0,
                "timestamp": "2026-10-17T03:00:00Z",
                "workspace_uri": "vscode://file/home/jonathan-aulson/projects/cost-architect",
                "project_id": "vna-texas",
                "work_item_id": "US-4821",
                "work_item_title": "Fix patient intake form bug",
                "work_type": "implementation",
                "branch": "feature/us-4821",
                "expected_account": "vna-copilot",
                "observed_account": "allata-copilot",
                "account_source": "telemetry.identity",
                "account_policy": "mismatch",
                "confidence": 0.95,
                "source": "vscode-extension",
                "notes": "manual override required",
            }
        ]
    ).to_csv(csv, index=False)

    df = load_context(str(csv))
    assert df.iloc[0]["project_id"] == "vna-texas"


def test_join_context_attaches_latest_observation_per_turn():
    telemetry = _token_rows()
    context = pd.DataFrame(
        [
            {
                "run_id": "run-1",
                "turn_index": 0,
                "timestamp": "2026-10-17T03:00:00Z",
                "workspace_uri": "vscode://file/home/jonathan-aulson/projects/cost-architect",
                "project_id": "vna-texas",
                "work_item_id": "US-4821",
                "work_item_title": "Fix patient intake form bug",
                "work_type": "implementation",
                "branch": "feature/us-4821",
                "expected_account": "vna-copilot",
                "observed_account": "allata-copilot",
                "account_source": "telemetry.identity",
                "account_policy": "mismatch",
                "confidence": 0.6,
                "source": "vscode-extension",
                "notes": "first observation",
            },
            {
                "run_id": "run-1",
                "turn_index": 0,
                "timestamp": "2026-10-17T03:00:05Z",
                "workspace_uri": "vscode://file/home/jonathan-aulson/projects/cost-architect",
                "project_id": "vna-texas",
                "work_item_id": "US-4821",
                "work_item_title": "Fix patient intake form bug",
                "work_type": "implementation",
                "branch": "feature/us-4821",
                "expected_account": "vna-copilot",
                "observed_account": "vna-copilot",
                "account_source": "telemetry.identity",
                "account_policy": "match",
                "confidence": 0.99,
                "source": "vscode-extension",
                "notes": "corrected after account switch",
            },
        ]
    )

    merged = join_context(telemetry, context)
    assert merged.loc[merged["turn_index"] == 0, "observed_account"].iloc[0] == "vna-copilot"
    assert merged.loc[merged["turn_index"] == 0, "account_policy"].iloc[0] == "match"
    assert merged.loc[merged["turn_index"] == 1, "observed_account"].isna().iloc[0]
