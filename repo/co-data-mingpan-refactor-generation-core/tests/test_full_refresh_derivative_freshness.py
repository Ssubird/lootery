from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from co_data_mingpan.artifact_pointer import build_pointer, publish


ROOT = Path(__file__).resolve().parents[1]


def load_full_refresh_module():
    path = ROOT / "scripts" / "run_full_refresh.py"
    spec = importlib.util.spec_from_file_location("full_refresh_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def publish_derivatives(root: Path, pointer_dir: Path, periods: dict[str, str]) -> None:
    for component, period in periods.items():
        artifact = root / "artifacts" / component / "payload.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps({"component": component}), encoding="utf-8")
        pointer = build_pointer(
            component,
            artifact_path=artifact,
            root=root,
            trained_through=period,
            update_type="refit",
        )
        publish(pointer, pointer_dir=pointer_dir)


def test_derivative_reuse_requires_all_three_pointers_at_latest_draw(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = load_full_refresh_module()
    history = tmp_path / "data" / "raw" / "keno8_history.json"
    history.parent.mkdir(parents=True)
    history.write_text(json.dumps([{"period": "2026228", "numbers": [1]}]), encoding="utf-8")
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    publish_derivatives(
        tmp_path,
        pointer_dir,
        {component: "2026228" for component in module.DERIVATIVE_COMPONENTS},
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "POINTER_DIR", pointer_dir)

    status = module._fresh_derivative_status()

    assert status["fresh"] is True
    assert set(status["trained_through"]) == set(module.DERIVATIVE_COMPONENTS)


def test_one_stale_derivative_pointer_forces_refresh(tmp_path: Path, monkeypatch) -> None:
    module = load_full_refresh_module()
    history = tmp_path / "data" / "raw" / "keno8_history.json"
    history.parent.mkdir(parents=True)
    history.write_text(json.dumps([{"period": "2026228", "numbers": [1]}]), encoding="utf-8")
    pointer_dir = tmp_path / "reports" / "experiments" / "pointers"
    publish_derivatives(
        tmp_path,
        pointer_dir,
        {
            "base_events": "2026228",
            "residual_memory": "2026227",
            "policy_rows": "2026228",
        },
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "POINTER_DIR", pointer_dir)

    status = module._fresh_derivative_status()

    assert status["fresh"] is False
    assert status["trained_through"]["residual_memory"] == "2026227"
