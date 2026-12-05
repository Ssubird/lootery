import json
from pathlib import Path

from co_data_mingpan.anchor_pipeline.ticket_policy_rank_audit import build


def write_upstream_archive(root: Path, period: str, rows: list[tuple[float, list[int]]]) -> None:
    path = root / period / "live_forecast.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "target_period": period,
                "top_k": [{"score": score, "ticket": ticket} for score, ticket in rows],
            }
        ),
        encoding="utf-8",
    )


def test_rank_audit_uses_frozen_ticket_order_and_actual_hits(tmp_path: Path) -> None:
    rows = [
        (0.9, [1, 2, 30, 31, 32]),
        (0.8, [1, 3, 33, 34, 35]),
        (0.7, [1, 4, 36, 37, 38]),
        (0.6, [1, 5, 39, 40, 41]),
        (0.5, [1, 6, 42, 43, 44]),
    ]
    write_upstream_archive(tmp_path, "2026200", rows)

    report = build(tmp_path, {"2026200": {1, 2, 3, 4, 5, 6}})

    assert report["n"] == 1
    assert report["top1_avg_hits"] == 2
    assert report["top5_ticket_avg_hits"] == 2
    assert report["bottom5_ticket_avg_hits"] == 2
    assert report["direct_rank_enabled"] is False
    assert report["production_role"] == "upstream_feature_source_only"
