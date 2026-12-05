"""Generate the initial artifact pointers (P0-3 migration only).

For each derivative component, pick the newest dated legacy artifact, derive its
actual training cutoff from its content, hash it, and publish the responsibility-
named pointer. After this one-time migration, only run_derivative_refresh.py
publishes pointers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.artifact_pointer import build_pointer, publish, resolve  # noqa: E402

POINTER_DIR = ROOT / "reports" / "experiments" / "pointers"
EXPERIMENTS_DIR = ROOT / "reports" / "experiments"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"

COMPONENTS: tuple[tuple[str, str, str], ...] = (
    ("policy_rows", "v57b_stage22_on_refreshed_augmented_gpt_data_*", "stage22b_xuan5_policy_rows.json"),
    ("base_events", "v54_gpt_data_base_events_*", "gpt_data_validation_report.json"),
    ("residual_memory", "v55b_stage35_on_refreshed_gpt_data_*", "stage35_residual_candidate_memory.json"),
)


def _newest_artifact(pattern: str, filename: str) -> Path:
    candidates = sorted(
        (p for p in EXPERIMENTS_DIR.glob(pattern) if (p / filename).exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"no {pattern}/{filename} under {EXPERIMENTS_DIR}")
    return candidates[0] / filename


def _artifact_trained_through(component: str, artifact: Path) -> str:
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    if component == "policy_rows":
        rows = payload if isinstance(payload, list) else payload.get("rows") or []
        periods = [str(row.get("period") or row.get("target_period") or "") for row in rows]
    elif component == "residual_memory":
        historical = payload.get("historical_rankings_by_period") or {}
        periods = [str(period) for period in historical]
    elif component == "base_events":
        periods = [str(row.get("period") or "") for row in payload.get("recent_examples") or []]
    else:
        raise ValueError(f"unsupported bootstrap component: {component!r}")
    valid = [period for period in periods if period.isdigit()]
    if not valid:
        raise ValueError(f"cannot derive trained_through for {component!r} from {artifact}")
    return max(valid, key=int)


def main() -> int:
    for component, pattern, filename in COMPONENTS:
        artifact = _newest_artifact(pattern, filename)
        pointer = build_pointer(
            component,
            artifact_path=artifact,
            root=ROOT,
            trained_through=_artifact_trained_through(component, artifact),
            update_type="refit",
        )
        target = publish(pointer, pointer_dir=POINTER_DIR)
        # verify the freshly written pointer resolves cleanly end-to-end
        resolve(component, pointer_dir=POINTER_DIR, root=ROOT)
        print(f"[OK] {component}: {target}  artifact={pointer.path}  sha={pointer.content_sha[:12]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
