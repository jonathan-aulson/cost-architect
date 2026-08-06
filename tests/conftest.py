"""Shared fixtures for the Cost Architect engine test suite."""

import pytest


@pytest.fixture
def model_profiles():
    return {
        "gpt-4o": {
            "context_window": 128_000,
            "long_context_threshold": 100_000,
            "reasoning_configured": False,
            "cache_write_ratio": 0.3,
        },
        "o1": {
            "context_window": 200_000,
            "long_context_threshold": 150_000,
            "reasoning_configured": True,
            "cache_write_ratio": 0.3,
        },
    }


@pytest.fixture
def archetypes():
    return {
        "turns_per_run": {"dist": "negbinom", "r": 4, "p": 0.5},
        "tool_result_size": {"dist": "lognormal", "mu": 6.0, "sigma": 0.7},
        "cache_hit_rate": {"dist": "beta", "a": 5, "b": 2},
        "output_per_turn": {"dist": "lognormal", "mu": 5.5, "sigma": 0.6},
        "retry_rate": {"dist": "beta", "a": 1, "b": 20},
        "reasoning_multiplier": {"dist": "beta_scaled", "a": 2, "b": 5, "low": 1.0, "high": 6.0},
    }


@pytest.fixture
def workload_graph():
    """A small, fully stochastic two-task workload graph spanning both a
    non-reasoning and a reasoning-configured model, with volume distributions
    at every hierarchy level."""
    return {
        "org_id": "acme",
        "volume": {"working_days": 20},
        "teams": [
            {
                "team_id": "platform",
                "volume": {"active_users": {"dist": "negbinom", "r": 10, "p": 0.6}},
                "projects": [
                    {
                        "project_id": "codegen",
                        "volume": {"runs_per_day": {"dist": "negbinom", "r": 3, "p": 0.5}},
                        "tasks": [
                            {
                                "task_id": "pr_review",
                                "presumed_model": "gpt-4o",
                                "system_tokens": 800,
                                "tools_tokens": 300,
                                "tool_result_size": "tool_result_size",
                                "turns_per_run": "turns_per_run",
                                "cache_hit_rate": "cache_hit_rate",
                                "output_per_turn": "output_per_turn",
                                "retry_rate": "retry_rate",
                            },
                            {
                                "task_id": "deep_reasoning",
                                "presumed_model": "o1",
                                "system_tokens": 1000,
                                "tools_tokens": 400,
                                "tool_result_size": "tool_result_size",
                                "turns_per_run": "turns_per_run",
                                "cache_hit_rate": "cache_hit_rate",
                                "output_per_turn": "output_per_turn",
                                "retry_rate": "retry_rate",
                                "reasoning_multiplier": "reasoning_multiplier",
                            },
                        ],
                    }
                ],
            }
        ],
    }
