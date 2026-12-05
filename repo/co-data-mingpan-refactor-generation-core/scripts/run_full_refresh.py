#!/usr/bin/env python3
"""一键全刷新流水线 (claude_方案 v9 一键按钮)。

按顺序串行执行：
    1. data_update    — 拉最新开奖 / 重建 daily / 残差报告 / 回测
    2. update_settlement — 结算冻结的上期 ScoreSurface，更新 cadence/drift，冻结本期
    3. derivative_refresh — 每期重算派生产物, 把新开奖纳入 residual/policy/base events
    4. live_forecast  — 用最新 daily 报告重建 keno8_live_forecast.json
    5. live_gbm_forecast — 用已持久化的 verifier 模型给当前期打分 (不重训)
    6. 归档        — reports/archive/<target_period>/ 把本次产物完整快照

任一步失败立即 abort 并保留已生成产物，便于检查。
模型边界 (2026-08-19): 一键更新只吃数据、不动模型。派生产物每期重算，
                       因为它们承载"把这一期开奖纳入"；GBM verifier 与
                       LotteryGPT 核心都只在手动命令下重训:
                         scripts/run_verifier_retrain.py  (GBM verifier)
                         scripts/run_core_retrain.py      (LotteryGPT 核心)

Phase 4 (2026-06-11): 移除 legacy_three_line_refresh — 它的 archive 数据源来自不会
                       自动刷新的外部 codex 仓，永远落后 >7 期被 daily.py native
                       fallback 取代，对主推零影响，却因硬 abort 拖垮整条链。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.artifact_generation import (  # noqa: E402
    json_generation_id,
    publish_generation,
    validate_published_generation,
)
from co_data_mingpan.artifact_pointer import resolve  # noqa: E402
from co_data_mingpan.evaluation.refresh_audit import compare, snapshot  # noqa: E402
from co_data_mingpan.run_progress import write_progress  # noqa: E402

# 完整步骤定义：name / cmd / required_output_path（用于校验是否真的写了文件）
PIPELINE: list[dict] = [
    {
        "name": "data_update",
        "desc": "拉最新开奖 + 重建 daily + 残差报告",
        "cmd": [sys.executable, "scripts/run_data_update.py", "--skip-legacy"],
        "expect": "reports/daily_keno8/keno8_daily_prediction_report.json",
    },
    {
        "name": "update_settlement",
        "desc": "结算冻结曲面 + 更新 32/128 期 cadence + 冻结当前 forecast",
        "cmd_factory": "_settlement_cmd",
        "expect_factory": "_settlement_expect",
    },
    {
        "name": "derivative_refresh",
        "desc": "重算 base events、residual memory 与 policy rows（把新开奖纳入）",
        "cmd_factory": "_derivative_cmd",
        "expect_factory": "_derivative_expect",
    },
    {
        "name": "build_live_forecast",
        "desc": "用最新 daily 报告重建 live forecast (target 切到下一未开奖期)",
        "cmd": [sys.executable, "scripts/build_live_forecast.py"],
        "expect": "reports/daily_keno8/keno8_live_forecast.json",
    },
    {
        "name": "verifier_retrain",
        "desc": "重训 GBM verifier 并落盘（只有 --retrain-model 时执行）",
        "cmd": [sys.executable, "scripts/run_verifier_retrain.py"],
        "expect": "models/verifier/verifier_gbm.joblib",
        "model_step": True,
    },
    {
        "name": "live_gbm_forecast",
        "desc": "加载已持久化的 verifier 模型，给当前期打分",
        "cmd": [sys.executable, "scripts/run_live_gbm_forecast.py",
                "--output-dir", "reports/experiments/live_forecast"],
        "expect": "reports/experiments/live_forecast/live_forecast.json",
    },
]


def _derivative_cmd(output_dir: Path) -> list[str]:
    return [sys.executable, "scripts/run_derivative_refresh.py",
            "--output-dir", str(output_dir / "_derivative")]


def _settlement_cmd(output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/run_update_settlement.py",
        "--output-dir",
        str(output_dir / "_update_settlement"),
    ]


def _settlement_expect(output_dir: Path) -> Path:
    return output_dir / "_update_settlement" / "update_settlement_summary.json"


def _derivative_expect(output_dir: Path) -> Path:
    """Resolve the policy-row artifact reported by derivative refresh."""
    summary_path = output_dir / "_derivative" / "derivative_pipeline_summary.json"
    if not summary_path.exists():
        return summary_path  # 未跑就期待 summary 文件，校验时会 fail
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return summary_path
    rows_dir = summary.get("outputs", {}).get("policy_rows_dir")
    if not rows_dir:
        return summary_path
    return Path(rows_dir) / "policy_rows.json"


_DYNAMIC_FACTORIES = {
    "_settlement_cmd": _settlement_cmd,
    "_settlement_expect": _settlement_expect,
    "_derivative_cmd": _derivative_cmd,
    "_derivative_expect": _derivative_expect,
}

EXPERIMENTS_DIR = ROOT / "reports" / "experiments"
POINTER_DIR = EXPERIMENTS_DIR / "pointers"
REFRESH_AUDIT_PATH = ROOT / "reports" / "daily_keno8" / "refresh_audit.json"
DERIVATIVE_COMPONENTS = ("base_events", "residual_memory", "policy_rows")
SETTLEMENT_STATE_DIR = ROOT / "reports" / "forward_registry" / "production_surfaces"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_refresh_audit(before_snapshot: dict) -> dict:
    audit = {"generated_at": _now(), **compare(before_snapshot, snapshot(ROOT))}
    REFRESH_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFRESH_AUDIT_PATH.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return audit


def _write_archived_refresh_audit(archive_info: dict, audit: dict) -> None:
    archive_dir = archive_info.get("archive_dir")
    if not archive_dir:
        return
    path = Path(archive_dir) / "refresh_audit.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_step(step: dict, output_dir: Path) -> tuple[list[str], Path]:
    cmd_factory = step.get("cmd_factory")
    if cmd_factory:
        cmd = _DYNAMIC_FACTORIES[cmd_factory](output_dir)
    else:
        cmd = list(step["cmd"])
    expect_factory = step.get("expect_factory")
    if expect_factory:
        expect = _DYNAMIC_FACTORIES[expect_factory](output_dir)
    else:
        expect = ROOT / step["expect"]
    return cmd, expect


def _run_step(step: dict, log_path: Path, output_dir: Path) -> dict:
    cmd, expect_path = _resolve_step(step, output_dir)
    started = time.time()
    print(f"\n========== [{step['name']}] {step['desc']} ==========")
    print(f"$ {' '.join(cmd)}")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n========== {_now()} step={step['name']} ==========\n")
        fh.write(f"$ {' '.join(cmd)}\n")
    # 强制注入本仓库 src 到 PYTHONPATH，避免子进程拿到全局 site-packages 的旧版 co_data_mingpan。
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path + os.pathsep + env.get("PYTHONPATH", "")
    # Derivative refit remains the heaviest step; expose a distinct timeout.
    timeout_sec = 3000 if step["name"] == "derivative_refresh" else 1800
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    elapsed = time.time() - started
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"--- stdout (exit={result.returncode}, {elapsed:.1f}s) ---\n")
        fh.write(result.stdout)
        if result.stderr:
            fh.write("--- stderr ---\n")
            fh.write(result.stderr)
    print(result.stdout[-500:] if result.stdout else "(no stdout)")
    if result.returncode != 0 and result.stderr:
        print("--- stderr ---")
        print(result.stderr[-4000:])
    # The derivative output path is reported by its summary after the step completes.
    if step.get("expect_factory"):
        expect_path = _DYNAMIC_FACTORIES[step["expect_factory"]](output_dir)
    output_exists = expect_path.exists()
    return {
        "step": step["name"],
        "desc": step["desc"],
        "exit_code": result.returncode,
        "elapsed_seconds": round(elapsed, 1),
        "expect_path": str(expect_path),
        "expect_exists": output_exists,
        "ok": result.returncode == 0 and output_exists,
    }


def _skip_result(step: dict, expect_path: Path, reason: str) -> dict:
    return {
        "step": step["name"],
        "desc": step["desc"],
        "exit_code": 0,
        "elapsed_seconds": 0.0,
        "expect_path": str(expect_path),
        "expect_exists": expect_path.exists(),
        "ok": True,
        "skipped": True,
        "reason": reason,
    }


def _archive_forecast_generation(archive_dir: Path) -> list[str]:
    source_dir = ROOT / "reports" / "experiments" / "live_forecast"
    filenames = ("daily_forecast.json", "live_forecast.json")
    validate_published_generation(source_dir, filenames)
    sources = {filename: source_dir / filename for filename in filenames}
    generation_id = json_generation_id(sources)
    publish_generation(sources, archive_dir, generation_id=generation_id)
    validate_published_generation(archive_dir, filenames)
    return [*filenames, "generation.json"]


def _archive(target_period: str, archive_root: Path) -> dict:
    """把本次跑的关键产物快照到 reports/archive/<period>/."""
    archive_dir = archive_root / target_period
    archive_dir.mkdir(parents=True, exist_ok=True)
    snapshots = [
        ("reports/daily_keno8/keno8_daily_prediction_report.json", "daily_prediction_report.json"),
        ("reports/daily_keno8/keno8_daily_prediction_report.md", "daily_prediction_report.md"),
        ("reports/daily_keno8/keno8_live_forecast.json", "heuristic_live_forecast.json"),
        ("reports/daily_keno8/refresh_audit.json", "refresh_audit.json"),
        ("reports/fusion_meta_experiment/keno8_residual_attention_model.json", "residual_attention_model.json"),
    ]
    copied = _archive_forecast_generation(archive_dir)
    for src, dst_name in snapshots:
        src_path = ROOT / src
        if src_path.exists():
            shutil.copy2(src_path, archive_dir / dst_name)
            copied.append(dst_name)
    validate_published_generation(
        archive_dir,
        ("daily_forecast.json", "live_forecast.json"),
    )
    return {"archive_dir": str(archive_dir), "files_copied": copied}


def _current_target_period() -> str | None:
    live_path = ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json"
    if not live_path.exists():
        return None
    try:
        d = json.loads(live_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return str(d.get("period") or "")


def _history_max_period() -> str | None:
    path = ROOT / "data" / "raw" / "keno8_history.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError(f"history file must be a list: {path}")
    periods = [str(row.get("period") or "") for row in payload if isinstance(row, dict) and row.get("period")]
    return max(periods, key=int) if periods else None


def _fresh_derivative_status() -> dict:
    history_max = _history_max_period()
    pointers = {
        component: resolve(component, pointer_dir=POINTER_DIR, root=ROOT)
        for component in DERIVATIVE_COMPONENTS
    }
    trained_through = {
        component: pointer.trained_through
        for component, pointer in pointers.items()
    }
    paths = {
        component: str(pointer.resolved_path(root=ROOT))
        for component, pointer in pointers.items()
    }
    fresh = bool(
        history_max
        and all(period == history_max for period in trained_through.values())
    )
    return {
        "fresh": fresh,
        "history_max_period": history_max,
        "trained_through": trained_through,
        "artifact_paths": paths,
    }


def _can_bootstrap_derivatives() -> bool:
    """Bootstrap derivatives whenever the settlement step's prerequisite is absent.

    ``update_settlement`` hard-requires ``pointers/policy_rows.json``. That file is
    produced by the *later* ``derivative_refresh`` step, so without this bootstrap
    the pipeline can never seed itself on a fresh checkout.

    The previous guard additionally refused to bootstrap when a frozen forecast or
    settlement history existed. That is a deadlock: if the pointer is missing but a
    frozen forecast exists (e.g. after a partially-completed run, or after someone
    clears ``reports/experiments/pointers``), settlement cannot run and no recovery
    path exists — the run dies with ``required settlement input missing``. Since
    bootstrapping only *creates* the missing prerequisite and never rewrites frozen
    forecasts, the pointer's absence is the only condition that matters. The extra
    state is reported as a recovery warning instead of blocking.
    """
    pointer = POINTER_DIR / "policy_rows.json"
    if pointer.exists():
        return False
    forecasts_dir = SETTLEMENT_STATE_DIR / "forecasts"
    has_frozen_forecast = forecasts_dir.exists() and any(forecasts_dir.glob("*.json"))
    settlements_path = SETTLEMENT_STATE_DIR / "settlements.jsonl"
    has_settlement_history = settlements_path.exists() and settlements_path.stat().st_size > 0
    if has_frozen_forecast or has_settlement_history:
        print(
            "[derivative_bootstrap] RECOVERY: settlement prerequisite "
            f"{pointer} is missing while settlement state already exists "
            f"(frozen_forecast={has_frozen_forecast}, settlement_history={has_settlement_history}). "
            "Re-deriving derivatives so settlement can proceed; frozen forecasts are left untouched.",
            flush=True,
        )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="一键全更新流水线")
    parser.add_argument("--output-dir", type=Path, required=True, help="任务沙盒输出目录，pipeline 日志写到这里")
    parser.add_argument("--skip", nargs="*", default=[], help="跳过指定 step（debug 用）")
    parser.add_argument(
        "--retrain-model",
        action="store_true",
        help="连基模一起更新：先重训并落盘 GBM verifier，再用新模型打分。"
             "不给这个开关时模型保持冻结，只吃新开奖数据。",
    )
    parser.add_argument(
        "--reuse-fresh-derivatives",
        action="store_true",
        help="若 policy rows 已覆盖最新开奖期，则显式复用派生产物",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "pipeline.log"
    summary_path = args.output_dir / "pipeline_summary.json"
    archive_root = ROOT / "reports" / "archive"

    started = time.time()
    before_snapshot = snapshot(ROOT)
    results: list[dict] = []
    failed_step: str | None = None
    total_steps = len(PIPELINE)
    for idx, step in enumerate(PIPELINE, start=1):
        if step["name"] in args.skip:
            results.append({"step": step["name"], "skipped": True})
            continue
        if step.get("model_step") and not args.retrain_model:
            results.append(_skip_result(
                step,
                ROOT / step["expect"],
                "模型保持冻结（未给 --retrain-model）",
            ))
            continue
        if step["name"] == "update_settlement" and _can_bootstrap_derivatives():
            bootstrap_step = next(item for item in PIPELINE if item["name"] == "derivative_refresh")
            write_progress(
                args.output_dir,
                step=idx,
                total=total_steps,
                label="首次运行：初始化派生产物",
            )
            bootstrap = _run_step(bootstrap_step, log_path, args.output_dir)
            bootstrap["step"] = "derivative_bootstrap"
            bootstrap["desc"] = "空白状态下初始化结算所需派生产物"
            results.append(bootstrap)
            if not bootstrap["ok"]:
                failed_step = "derivative_bootstrap"
                break
        write_progress(args.output_dir, step=idx, total=total_steps, label=step["desc"])
        if step["name"] == "derivative_refresh" and args.reuse_fresh_derivatives:
            status = _fresh_derivative_status()
            if status["fresh"]:
                reason = (
                    f"all derivative pointers cover history {status['history_max_period']} "
                    f"({status['trained_through']})"
                )
                r = _skip_result(step, Path(status["artifact_paths"]["policy_rows"]), reason)
            else:
                print(
                    "[derivative_refresh] reuse rejected: "
                    f"history={status['history_max_period']} pointers={status['trained_through']}"
                )
                r = _run_step(step, log_path, args.output_dir)
        else:
            r = _run_step(step, log_path, args.output_dir)
        results.append(r)
        if not r["ok"]:
            failed_step = step["name"]
            break
    target_period = _current_target_period()
    archive_info: dict = {}
    if target_period and not failed_step:
        archive_info = _archive(target_period, archive_root)
        print(f"\n[OK] 归档到 {archive_info['archive_dir']} · {len(archive_info['files_copied'])} 个文件")

    refresh_audit = _write_refresh_audit(before_snapshot)
    if not failed_step and refresh_audit["state"] == "stale":
        failed_step = "refresh_audit"
        print(f"[FAIL] refresh audit: {refresh_audit['reason']}")
    _write_archived_refresh_audit(archive_info, refresh_audit)

    write_progress(
        args.output_dir,
        step=total_steps,
        total=total_steps,
        label=f"失败：{failed_step}" if failed_step else "全部完成",
        phase="failed" if failed_step else "done",
    )

    elapsed_total = time.time() - started
    payload = {
        "kind": "full_refresh",
        "started_at": datetime.fromtimestamp(time.time() - elapsed_total, tz=timezone.utc).isoformat(timespec="seconds"),
        "finished_at": _now(),
        "elapsed_seconds": round(elapsed_total, 1),
        "target_period": target_period,
        "status": "failed" if failed_step else "success",
        "failed_step": failed_step,
        "results": results,
        "archive": archive_info,
        "refresh_audit": refresh_audit,
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] pipeline summary: {summary_path}")
    print(f"[OK] total elapsed: {elapsed_total:.1f}s")
    if failed_step:
        print(f"[FAIL] step '{failed_step}' failed; subsequent steps skipped")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
