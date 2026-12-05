from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from experiments.stage35a_protected0_ablation import run as stage35a
from experiments.stage35b_objective_block5_wilson import run as stage35b


@dataclass(frozen=True)
class ReplayRow:
    config: object


class Stage35Stub:
    def __init__(self) -> None:
        self.prepared_events: object | None = None
        self.replayed_events: list[object] = []

    def read_json(self, path: object) -> dict[str, object]:
        return {}

    def parse_events(self, validation: object, min_events: int) -> list[dict[str, object]]:
        return [{"period": "1"}]

    def prepare_events(self, events: object, cuts: object) -> tuple[str, ...]:
        self.prepared_events = ("prepared",)
        return self.prepared_events

    def grid(self, args: object) -> list[object]:
        return [SimpleNamespace(name="config")]

    def replay_single(self, events: object, config: object, cuts: object) -> ReplayRow:
        self.replayed_events.append(events)
        return ReplayRow(config)

    def promotion_gate(self, row: ReplayRow, **kwargs: object) -> dict[str, bool]:
        return {"passes": True}

    def rank_key_from_objective(self, row: ReplayRow, cuts: object, *, objective: str) -> tuple[int]:
        return (1,)


def test_stage35a_run_prepares_raw_events_before_replay(monkeypatch, tmp_path) -> None:
    stage35 = Stage35Stub()
    monkeypatch.setattr(stage35a, "load_stage35", lambda: stage35)
    monkeypatch.setattr(stage35a, "stage35_args", lambda module, config: object())
    monkeypatch.setattr(stage35a, "select_winner_bypassing_gate", lambda rows: rows[0])
    monkeypatch.setattr(stage35a, "load_protected5_reference", lambda path: {})
    monkeypatch.setattr(stage35a, "build_payload", lambda *args, **kwargs: {})
    monkeypatch.setattr(stage35a, "write_outputs", lambda payload, output_dir: None)
    config = SimpleNamespace(
        validation_report=tmp_path / "validation.json",
        min_events=1,
        prefix_cuts=(5,),
        protected5_report=tmp_path / "reference.json",
        output_dir=tmp_path,
    )

    stage35a.run(config)

    assert stage35.replayed_events == [stage35.prepared_events]


def test_stage35b_shortlist_prepares_raw_events_before_replay(tmp_path) -> None:
    stage35 = Stage35Stub()
    config = SimpleNamespace(
        validation_report=tmp_path / "validation.json",
        min_events=1,
        prefix_cuts=(5, 12),
        shortlist_size=1,
    )

    rows = stage35b.build_shortlist(stage35, object(), config)

    assert len(rows) == 1
    assert stage35.replayed_events == [stage35.prepared_events]
