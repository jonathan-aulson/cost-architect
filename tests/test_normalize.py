"""Tests for telemetry.normalize: each vendor's native log fixture must
normalize into the standard telemetry CSV schema expected by refit.refit,
with vendor cache/reasoning fields correctly mapped and missing columns
filled with nulls.
"""

import json
import math
import os

import pandas as pd
import pytest

from refit.refit import REQUIRED_COLUMNS, derive_run_features, load_telemetry
from telemetry.normalize import normalize_claude_code, normalize_copilot_cli, normalize_vscode

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


def _is_null(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def test_claude_code_normalizes_to_standard_schema_and_maps_cache_fields():
    df = normalize_claude_code(os.path.join(FIXTURES_DIR, "claude_code_sample.jsonl"))

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 5

    first_turn = df.iloc[0]
    assert first_turn["run_id"] == "run-abc123"
    assert first_turn["model_id"] == "claude-sonnet-4"
    assert first_turn["archetype"] == "agentic_coding_medium_repo"
    assert first_turn["input_uncached"] == 4200  # Anthropic input_tokens excludes cache.
    assert first_turn["cache_write"] == 1500  # cache_creation_input_tokens
    assert first_turn["cache_read"] == 0  # cache_read_input_tokens
    assert first_turn["output"] == 620
    assert _is_null(first_turn["retry_of"])
    assert first_turn["parent_run_id"] is None

    retry_row = df.iloc[2]
    assert retry_row["run_id"] == "run-abc123"
    assert retry_row["turn_index"] == 1
    assert not _is_null(retry_row["retry_of"])
    # Reasoning is UNOBSERVABLE for this source: the Anthropic Messages API
    # does not break thinking tokens out of output_tokens, and emits no
    # `thinking_tokens` field at all. The fixture used to carry a phantom
    # 210 that no real export could produce.
    assert _is_null(retry_row["reasoning"])


def test_copilot_cli_normalizes_to_standard_schema_and_backs_out_cached_tokens():
    df = normalize_copilot_cli(os.path.join(FIXTURES_DIR, "copilot_cli_sample.jsonl"))

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 5

    reasoning_turn = df.iloc[1]
    assert reasoning_turn["run_id"] == "session-xyz"
    assert reasoning_turn["model_id"] == "o1"
    # prompt_tokens (6400) includes the 4200 cached tokens; input_uncached
    # must have the cached subset backed out.
    assert reasoning_turn["input_uncached"] == 6400 - 4200
    assert reasoning_turn["cache_read"] == 4200
    # completion_tokens (1500) includes the 650 reasoning tokens.
    assert reasoning_turn["output"] == 1500 - 650
    assert reasoning_turn["reasoning"] == 650
    assert _is_null(reasoning_turn["retry_of"])

    # OpenAI-style usage has no cache-write concept: always null.
    assert df["cache_write"].isna().all()

    retry_row = df.iloc[2]
    assert not _is_null(retry_row["retry_of"])
    assert retry_row["turn_index"] == 1


def test_vscode_normalizes_to_standard_schema_and_fills_missing_columns_with_null():
    df = normalize_vscode(os.path.join(FIXTURES_DIR, "vscode_sample.csv"))

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == 5

    second_turn = df.iloc[1]
    assert second_turn["run_id"] == "conv-1"
    assert second_turn["input_uncached"] == 4200 - 2500
    assert second_turn["cache_read"] == 2500
    assert second_turn["output"] == 500
    assert _is_null(second_turn["retry_of"])

    # This telemetry export tracks neither cache writes nor reasoning tokens.
    assert df["cache_write"].isna().all()
    assert df["reasoning"].isna().all()
    # parent_run_id is not tracked by any of the three vendor sources.
    assert df["parent_run_id"].isna().all()

    retry_row = df.iloc[2]
    assert not _is_null(retry_row["retry_of"])
    assert retry_row["turn_index"] == 1


@pytest.mark.parametrize(
    "normalizer,fixture_name",
    [
        (normalize_claude_code, "claude_code_sample.jsonl"),
        (normalize_copilot_cli, "copilot_cli_sample.jsonl"),
        (normalize_vscode, "vscode_sample.csv"),
    ],
)
def test_normalized_output_is_consumable_by_refit(tmp_path, normalizer, fixture_name):
    """A normalized CSV must round-trip through refit's own CSV loader and
    per-run feature derivation without errors."""
    df = normalizer(os.path.join(FIXTURES_DIR, fixture_name))

    telemetry_dir = tmp_path / "telemetry"
    telemetry_dir.mkdir()
    output_path = telemetry_dir / "normalized.csv"
    df.to_csv(output_path, index=False)

    loaded = load_telemetry(str(telemetry_dir))
    assert list(loaded.columns) == list(REQUIRED_COLUMNS)

    features = derive_run_features(loaded)
    # Each fixture has 2 runs, each with 2 original turns (one of which was
    # retried); derive_run_features must exclude the retry row from the
    # per-run turn count and report retry_rate == 1/2 for the retried run.
    assert len(features) == 2
    assert set(features["turns_per_run"]) == {2}
    retried_run = features.loc[features["retry_rate"] > 0]
    assert len(retried_run) == 1
    assert retried_run.iloc[0]["retry_rate"] == pytest.approx(0.5)


def test_python_normalizers_agree_that_output_excludes_reasoning():
    """Decision D-B. `output` is the BASE output; `reasoning` is separate and
    never folded into it. The three Python normalizers disagreed: claude-code
    reported output_tokens (which INCLUDES thinking) alongside a reasoning
    breakout read from a field Anthropic does not emit, while copilot-cli
    subtracted reasoning back out. The engine multiplies output_per_turn by
    reasoning_multiplier, so an `output` that already includes reasoning
    double-counts it on every calibrated archetype.
    """
    claude = normalize_claude_code(os.path.join(FIXTURES_DIR, "claude_code_sample.jsonl"))
    # Anthropic cannot separate thinking from output_tokens, so reasoning is
    # null -- never a fabricated 0, which would assert "this model never
    # reasons" and let refit fit a degenerate multiplier of exactly 1.0.
    assert claude["reasoning"].isna().all()
    assert claude["output"].tolist() == [620, 540, 540, 410, 380]

    copilot = normalize_copilot_cli(os.path.join(FIXTURES_DIR, "copilot_cli_sample.jsonl"))
    raw = [json.loads(line) for line in open(
        os.path.join(FIXTURES_DIR, "copilot_cli_sample.jsonl"), encoding="utf-8") if line.strip()]
    for i, record in enumerate(raw):
        usage = record["usage"]
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        assert copilot.iloc[i]["output"] == usage["completion_tokens"] - reasoning

    vscode = normalize_vscode(os.path.join(FIXTURES_DIR, "vscode_sample.csv"))
    assert vscode["reasoning"].isna().all()


def test_claude_code_ignores_an_injected_thinking_token_count(tmp_path):
    """`normalize_claude_code` used to read `usage.thinking_tokens`, a field
    the Anthropic Messages API does not emit. Anything appearing under that
    name comes from a wrapper, not from the provider, and cannot be trusted
    as a separable count broken out of `output_tokens`. Reasoning stays null
    for this source so `reasoning_multiplier` is carried forward rather than
    fitted to a fabricated constant.
    """
    path = tmp_path / "injected.jsonl"
    path.write_text(json.dumps({
        "session_id": "run-1",
        "model": "claude-sonnet-4",
        "turn_index": 0,
        "workflow_tag": "demo",
        "tool_use_count": 1,
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 900,
            "thinking_tokens": 210,
        },
        "created_at": "2026-01-15T10:00:00Z",
    }) + "\n", encoding="utf-8")

    df = normalize_claude_code(str(path))

    assert _is_null(df.iloc[0]["reasoning"])
    assert df.iloc[0]["output"] == 900
