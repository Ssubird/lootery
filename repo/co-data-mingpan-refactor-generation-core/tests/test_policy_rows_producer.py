from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from co_data_mingpan.evaluation.walk_forward import RankingEvent

ROOT = Path(__file__).resolve().parents[1]
POLICY_ROWS_PATH = ROOT / "experiments" / "policy_rows_producer" / "run.py"


def load_policy_rows():
    spec = importlib.util.spec_from_file_location("policy_rows_for_tests", POLICY_ROWS_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["policy_rows_for_tests"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_memory_rankings_are_padded_to_full_keno8_permutation():
    policy_rows = load_policy_rows()
    memory = {
        "path": "memory.json",
        "source_names": ["augmented"],
        "historical": {"2026001": [[5, 2, 5, 1]]},
        "current": [[9, 8, 8]],
        "source_index": 0,
    }

    rankings = policy_rows.memory_rankings_by_period(memory)
    current = policy_rows.current_ranking(memory)

    assert rankings["2026001"][:3] == (5, 2, 1)
    assert len(rankings["2026001"]) == 80
    assert set(rankings["2026001"]) == set(range(1, 81))
    assert current[:2] == (9, 8)
    assert len(current) == 80


def test_override_base_events_preserves_actuals_and_walk_forward_periods():
    policy_rows = load_policy_rows()
    actual = frozenset({1, 2, 3})
    events_by_name = {
        "gpt_data": (
            RankingEvent("2026001", "gpt_data", tuple(range(1, 81)), actual),
            RankingEvent("2026002", "gpt_data", tuple(range(1, 81)), actual),
        )
    }
    current_by_name = {"gpt_data": tuple(range(1, 81))}
    memory = {
        "path": "memory.json",
        "source_names": ["augmented"],
        "historical": {"2026002": [[80, 79, 78]], "2026001": [[70, 69, 68]]},
        "current": [[60, 59, 58]],
        "source_index": 0,
    }

    audit = policy_rows.override_base_events(
        events_by_name,
        current_by_name,
        memory,
        base_model="gpt_data",
    )

    assert audit["overridden_period_count"] == 2
    assert [event.period for event in events_by_name["gpt_data"]] == ["2026001", "2026002"]
    assert events_by_name["gpt_data"][0].ranked[:3] == (70, 69, 68)
    assert events_by_name["gpt_data"][0].actual == actual
    assert current_by_name["gpt_data"][:3] == (60, 59, 58)


def test_policy_rows_loads_complete_legacy_dependency_graph() -> None:
    policy_rows = load_policy_rows()
    policy_module = policy_rows.load_policy_module()
    config = policy_rows.parse_args(["--residual-memory", "memory.json"])
    policy_module.build_stage20_config(
        policy_module.load_experiment_module(policy_module.STAGE20_PATH, "mingpan_source_smoke"),
        policy_rows.build_policy_config(policy_module, config),
    )
