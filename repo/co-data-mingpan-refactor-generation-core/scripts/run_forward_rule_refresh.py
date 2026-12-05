#!/usr/bin/env python3
"""Refresh the forward-rule web pipeline as a queued task."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.run_progress import write_progress  # noqa: E402
from webapp.services import rolling_overfit_rule_overview  # noqa: E402

SUMMARY_FILENAME = "forward_rule_refresh_summary.json"
ARCHIVE_DIR = ROOT / "reports" / "archive"
STEP_LABELS = {
    "update_data": "更新开奖数据与快乐8日报",
    "stage140_refresh": "Stage140 原池/补池规则流程",
    "stage144_refit": "Stage144 滚动过拟合出号",
    "stage145_random_space": "Stage145 随机空间实验",
    "stage154_rule_distill": "Stage154 强规则参考",
    "stage162_repeat_offset": "Stage162 重复牵引+偏移修正双通道",
    "stage163_sensitivity": "Stage163 双通道参数稳定性",
    "stage164_param_consensus": "Stage164 滚动参数共识主推",
    "stage165_recovery_gate": "Stage165 追邻失败后切线门控",
    "stage166_neighbor_sixcode": "Stage166 邻号6码滚动搜索",
}


@dataclass(frozen=True)
class SnapshotSpec:
    source_path: Path
    archive_name: str
    period_keys: tuple[str, ...]


SNAPSHOT_SPECS = (
    SnapshotSpec(
        ROOT / "experiments" / "stage140_forward_rule_pipeline" / "forward_rule_pipeline.json",
        "stage140_forward_rule_pipeline.json",
        ("target", "period"),
    ),
    SnapshotSpec(
        ROOT
        / "experiments"
        / "stage166_neighbor_offset_sixcode_sweep"
        / "neighbor_offset_sixcode_sweep.json",
        "stage166_neighbor_offset_sixcode_sweep.json",
        ("future_period",),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh Stage140/144/145/154/162-166 forward rules.")
    parser.add_argument("--output-dir", type=Path, required=True, help="runtime task output directory")
    parser.add_argument(
        "--skip-data-update",
        action="store_true",
        help="reuse data already refreshed by an immediately preceding full_refresh step",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def label_for(name: str) -> str:
    return STEP_LABELS.get(name, name)


def write_summary(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / SUMMARY_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def archive_forward_snapshots() -> list[dict]:
    archived: list[dict] = []
    for spec in SNAPSHOT_SPECS:
        payload = _read_snapshot_payload(spec)
        period = _nested_value(payload, spec.period_keys)
        if not period:
            raise ValueError(f"{spec.source_path} missing target period at {'.'.join(spec.period_keys)}")
        target_dir = ARCHIVE_DIR / str(period)
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / spec.archive_name
        shutil.copy2(spec.source_path, target_path)
        archived.append(
            {
                "period": str(period),
                "source": str(spec.source_path.relative_to(ROOT)),
                "target": str(target_path.relative_to(ROOT)),
            }
        )
    return archived


def _read_snapshot_payload(spec: SnapshotSpec) -> dict:
    if not spec.source_path.exists():
        raise FileNotFoundError(f"forward-rule snapshot missing: {spec.source_path}")
    payload = json.loads(spec.source_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"forward-rule snapshot is not an object: {spec.source_path}")
    return payload


def _nested_value(payload: dict, keys: tuple[str, ...]) -> object:
    value: object = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def main() -> int:
    args = parse_args()
    include_data_update = not args.skip_data_update
    steps = rolling_overfit_rule_overview.update_steps(include_data_update=include_data_update)
    current = {"step": 1, "total": len(steps), "label": "准备刷新"}

    def progress(step: int, total: int, spec: rolling_overfit_rule_overview.CommandSpec) -> None:
        current.update({"step": step, "total": total, "label": label_for(spec.name)})
        write_progress(args.output_dir, step=step, total=total, label=current["label"])

    try:
        results = rolling_overfit_rule_overview.run_update(
            progress=progress,
            include_data_update=include_data_update,
        )
    except Exception as exc:
        write_progress(
            args.output_dir,
            step=int(current["step"]),
            total=int(current["total"]),
            label=f"{current['label']}失败",
            phase="failed",
        )
        write_summary(args.output_dir, {"ok": False, "generated_at": now_iso(), "error": str(exc)})
        raise

    write_progress(
        args.output_dir,
        step=int(current["total"]),
        total=int(current["total"]),
        label="预测规则流程刷新完成",
        phase="done",
    )
    archived_snapshots = archive_forward_snapshots()
    payload = {
        "ok": True,
        "generated_at": now_iso(),
        "options": {"skip_data_update": args.skip_data_update},
        "steps": [asdict(row) for row in results],
        "archived_snapshots": archived_snapshots,
    }
    write_summary(args.output_dir, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
