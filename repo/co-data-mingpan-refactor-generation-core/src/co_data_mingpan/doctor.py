"""Repository readiness checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.data.repositories import LotteryHistoryRepository, PredictDataRepository
from co_data_mingpan.fusion.archive_three_line import load_archived_three_lines
from co_data_mingpan.sources.codex_stage2 import CodexStage2Reports


FORBIDDEN_IMPORT_PATTERNS = ("strong_pool12_", "direct_union10_", "two_ticket_union_", "dynamic_window_diverse_")


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run_doctor(config: AppConfig) -> dict[str, Any]:
    checks = [
        path_exists("raw_history", config.paths.raw_history),
        path_exists("predict_data", config.paths.predict_data),
        path_exists("charts_lite", config.paths.charts_lite),
        path_exists("charts_full", config.paths.charts_full),
        optional_legacy_charts(config.paths.interim_charts),
        path_exists("next_chart", config.paths.next_chart),
        path_exists("iztro_bridge", config.paths.iztro_root / "tools" / "iztro_bridge.js"),
        path_exists("iztro_lib", config.paths.iztro_root / "lib"),
        codex_reports(config),
        json_list_check("raw_history_rows", config.paths.raw_history),
        json_list_check("predict_rows", config.paths.predict_data),
        target_period_consistency(config),
        archive_three_line_report(config),
        forbidden_imports(config.root / "src"),
        forbidden_imports(config.root / "scripts"),
    ]
    return {
        "ok": all(check.ok for check in checks),
        "checks": [check.__dict__ for check in checks],
    }


def path_exists(name: str, path: Path) -> CheckResult:
    return CheckResult(name=name, ok=path.exists(), detail=str(path))


def optional_legacy_charts(path: Path) -> CheckResult:
    if path.exists():
        return CheckResult(name="interim_charts", ok=True, detail=str(path))
    return CheckResult(
        name="interim_charts",
        ok=True,
        detail=f"optional legacy overlay missing; native charts are used ({path})",
    )


def json_list_check(name: str, path: Path) -> CheckResult:
    if not path.exists():
        return CheckResult(name=name, ok=False, detail=f"missing {path}")
    payload = read_json(path)
    if not isinstance(payload, list):
        return CheckResult(name=name, ok=False, detail=f"not a list: {path}")
    return CheckResult(name=name, ok=True, detail=f"{len(payload)} rows")


def codex_reports(config: AppConfig) -> CheckResult:
    missing = [
        name
        for name in CodexStage2Reports.REQUIRED_FILES
        if not (config.paths.codex_stage2_reports_dir / name).exists()
    ]
    if not missing:
        return CheckResult(name="codex_stage2_reports", ok=True, detail="ok")
    return CheckResult(
        name="codex_stage2_reports",
        ok=True,
        detail=f"optional, missing: {missing}",
    )


def archive_three_line_report(config: AppConfig) -> CheckResult:
    required = config.three_lines.mode == "archive"
    if config.paths.archive_three_line_report is None:
        return CheckResult(name="archive_three_line_report", ok=not required, detail="missing configured path")
    try:
        report = load_archived_three_lines(config.paths.archive_three_line_report)
    except FileNotFoundError:
        return CheckResult(name="archive_three_line_report", ok=not required, detail="missing report")
    if report is None:
        return CheckResult(name="archive_three_line_report", ok=False, detail="missing report")
    scope = report.scope.get("scope", [])
    latest = str(scope[-1]) if isinstance(scope, list) and scope else ""
    expected = str(LotteryHistoryRepository(config.paths.raw_history).latest_settled().period)
    fresh = latest == expected
    ok = fresh or not required
    role = config.three_lines.archive_role
    detail = f"role={role}, latest_validation_period={latest}, expected={expected}"
    return CheckResult(name="archive_three_line_report", ok=ok, detail=detail)


def target_period(config: AppConfig) -> str:
    return PredictDataRepository(config.paths.predict_data).target_period()


def target_period_consistency(config: AppConfig) -> CheckResult:
    """Ensure the current prediction target follows the latest settled draw."""
    try:
        latest = str(LotteryHistoryRepository(config.paths.raw_history).latest_settled().period)
        predict_rows = read_json(config.paths.predict_data)
        if not isinstance(predict_rows, list):
            raise TypeError(f"predict data must be a list: {config.paths.predict_data}")
        settled = [
            str(row.get("period") or "")
            for row in predict_rows
            if isinstance(row, dict) and row.get("period") and row.get("numbers")
        ]
        pending = [
            str(row.get("period") or "")
            for row in predict_rows
            if isinstance(row, dict) and row.get("period") and not row.get("numbers")
        ]
        next_chart = read_json(config.paths.next_chart)
        if not isinstance(next_chart, dict):
            raise TypeError(f"next chart must be an object: {config.paths.next_chart}")
        expected = str(int(latest) + 1)
        predict_settled = max(settled, key=int) if settled else ""
        predict_target = max(pending, key=int) if pending else ""
        next_chart_period = str(next_chart.get("period") or "")
        values = {
            "latest_settled": latest,
            "predict_settled": predict_settled,
            "predict_target": predict_target,
            "next_chart": next_chart_period,
            "expected_next": expected,
        }
        mismatches = [
            name for name, actual, wanted in (
                ("predict_settled", predict_settled, latest),
                ("predict_target", predict_target, expected),
                ("next_chart", next_chart_period, expected),
            ) if actual != wanted
        ]
        detail = ", ".join(f"{name}={value}" for name, value in values.items())
        if mismatches:
            return CheckResult(
                name="target_period_consistency",
                ok=False,
                detail=f"mismatch={mismatches}; {detail}",
            )
        return CheckResult(name="target_period_consistency", ok=True, detail=detail)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        return CheckResult(name="target_period_consistency", ok=False, detail=str(exc))


def forbidden_imports(root: Path) -> CheckResult:
    if not root.exists():
        return CheckResult(name=f"forbidden_imports:{root.name}", ok=True, detail="missing root skipped")
    matches = []
    for path in root.rglob("*.py"):
        if path.name == "doctor.py":
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_IMPORT_PATTERNS:
            if pattern in text:
                matches.append(f"{path.relative_to(root.parent)}:{pattern}")
    return CheckResult(
        name=f"forbidden_imports:{root.name}",
        ok=not matches,
        detail="ok" if not matches else "; ".join(matches),
    )
