#!/usr/bin/env python3
"""Refresh Keno8 三线 archive — co-llm 单仓自闭环版本（Phase A）。

入口由 webapp data_update / full_refresh 调用。本版本**不再访问任何兄弟仓**：
- 不再 cd ../gemini_action_predict
- 不读 LEGACY_KENO8_ROOT 环境变量
- 不调外部 subprocess 跑别的仓的脚本

全部 14 个 legacy 步骤直接调用 src/co_data_mingpan/legacy_mingpan/{runner,core,tools}/ 模块。
任一步失败 → 立即 abort 报错，禁止 silent fallback。

最终产物：
- reports/local_inputs/keno8_mingpan12_data_line_fusion.json
- reports/fusion_meta_experiment/keno8_mingpan12_data_line_fusion.json
- reports/fusion_meta_experiment/keno8_mingpan12_data_line_fusion.md
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
VENDOR = ROOT / "vendor"

LOCAL_INPUT_JSON = ROOT / "reports" / "local_inputs" / "keno8_mingpan12_data_line_fusion.json"
LOCAL_REPORT_JSON = ROOT / "reports" / "fusion_meta_experiment" / "keno8_mingpan12_data_line_fusion.json"
LOCAL_REPORT_MD = ROOT / "reports" / "fusion_meta_experiment" / "keno8_mingpan12_data_line_fusion.md"


def _runner_module(name: str) -> str:
    return f"co_data_mingpan.legacy_mingpan.runner.{name}"


def _steps(issues: int, skip_data_update: bool) -> list[tuple[str, list[str]]]:
    """Pipeline 步骤定义。

    skip_data_update=True 时跳过 update_all_data / generate_next_chart / merge_predict_data
    （webapp data_update 任务在外层已经做了开奖数据拉取）。
    """
    steps: list[tuple[str, list[str]]] = []
    if not skip_data_update:
        steps += [
            ("legacy:update_all_data", ["-m", _runner_module("update_all_data"), "--games", "keno8"]),
            ("legacy:generate_next_chart", ["-m", _runner_module("generate_next_chart"), "keno8"]),
            ("legacy:merge_predict_data", ["-m", _runner_module("merge_predict_data"), "keno8"]),
        ]
    validation_dir = f"reports/mingpan_last{issues}"
    steps += [
        ("legacy:analyze_mingpan_prediction", ["-m", _runner_module("analyze_mingpan_prediction"), "--game", "keno8"]),
        (
            "legacy:validate_mingpan_last30",
            [
                "-m", _runner_module("validate_mingpan_last30"),
                "--game", "keno8",
                "--issues", str(issues),
                "--output-dir", validation_dir,
            ],
        ),
        ("legacy:same_chart_window_sweep", ["-m", _runner_module("experiment_mingpan_same_chart_window_sweep")]),
        ("legacy:precision_search", ["-m", _runner_module("experiment_mingpan_precision_search")]),
        ("legacy:dantuo_elbow", ["-m", _runner_module("experiment_mingpan_dantuo_elbow")]),
        ("legacy:dan_risk_hedge", ["-m", _runner_module("experiment_mingpan_dan_risk_hedge")]),
        ("legacy:expanded_signal_fusion", ["-m", _runner_module("experiment_mingpan_expanded_signal_fusion")]),
        ("legacy:pair_pool10_fusion", ["-m", _runner_module("experiment_mingpan_pair_pool10_fusion")]),
        ("legacy:directional_neighbor_fusion", ["-m", _runner_module("experiment_directional_neighbor_fusion")]),
        ("legacy:mystic_shape_profit", ["-m", _runner_module("experiment_mystic_shape_profit")]),
        ("legacy:line_fusion", ["-m", _runner_module("experiment_mingpan_line_fusion")]),
        ("legacy:agent_gpt_style", ["-m", _runner_module("experiment_agent_gpt_style")]),
        ("legacy:cover2x10_cost_fusion", ["-m", _runner_module("experiment_cover2x10_cost_fusion")]),
        ("legacy:current_fusion_recommendation", ["-m", _runner_module("current_fusion_recommendation")]),
        ("legacy:neighborhood_kernel_fusion", ["-m", _runner_module("experiment_neighborhood_kernel_fusion")]),
        ("legacy:main_state_pool_fusion", ["-m", _runner_module("experiment_main_state_pool_fusion")]),
        ("legacy:mingpan12_data_line_fusion", ["-m", _runner_module("experiment_mingpan12_data_line_fusion")]),
    ]
    return steps


def _run_step(name: str, args: list[str]) -> dict[str, Any]:
    cmd = [sys.executable, *args]
    started = time.time()
    print(f"\n========== [{name}] ==========")
    print("$ " + " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # 注入 src 到 PYTHONPATH 让 co_data_mingpan 包能被子进程 import
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    elapsed = time.time() - started
    if result.stdout:
        print(result.stdout[-1200:])
    if result.stderr:
        print(result.stderr[-1200:], file=sys.stderr)
    return {
        "step": name,
        "cmd": cmd,
        "exit_code": result.returncode,
        "elapsed_seconds": round(elapsed, 1),
        "ok": result.returncode == 0,
    }


def _read_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"legacy three-line report missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"legacy three-line report must be an object: {path}")
    current = payload.get("current")
    selected = payload.get("strict_fusion_selected")
    if not isinstance(current, dict):
        raise ValueError(f"legacy report missing 'current' object: {path}")
    if not isinstance(selected, dict):
        raise ValueError(f"legacy report missing 'strict_fusion_selected' object: {path}")
    pool = current.get("pool12_ge5")
    if not isinstance(pool, list) or len(pool) < 12:
        raise ValueError(f"legacy report current.pool12_ge5 must contain 12 numbers: {path}")
    return payload


def _publish_outputs() -> dict[str, Any]:
    """legacy 流水线把 fusion 报告写到 reports/fusion_meta_experiment/ ；
    把同一份 copy 到 reports/local_inputs/ 作为 daily.py archive 入口。
    """
    if not LOCAL_REPORT_JSON.exists():
        raise FileNotFoundError(
            f"legacy three-line report not produced: {LOCAL_REPORT_JSON}"
        )
    report = _read_report(LOCAL_REPORT_JSON)

    LOCAL_INPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LOCAL_REPORT_JSON, LOCAL_INPUT_JSON)
    copied = [str(LOCAL_INPUT_JSON), str(LOCAL_REPORT_JSON)]
    if LOCAL_REPORT_MD.exists():
        copied.append(str(LOCAL_REPORT_MD))
    return {
        "copied": copied,
        "scope": report.get("scope"),
        "current_pool12_ge5": report["current"].get("pool12_ge5"),
        "current_ming12_pair": report["current"].get("ming12_pair"),
        "current_kernel10": report["current"].get("kernel10"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh Keno8 三线 archive (co-llm self-contained).")
    parser.add_argument("--issues", type=int, default=180, help="validation 窗口期数")
    parser.add_argument(
        "--skip-data-update",
        action="store_true",
        help="跳过 update_all_data/generate_next_chart/merge_predict_data（当外层已经做过时）",
    )
    parser.add_argument(
        "--copy-only",
        action="store_true",
        help="不跑 legacy steps，只把已有 reports/fusion_meta_experiment/ archive 复制到 local_inputs。debug 用。",
    )
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    if not args.copy_only:
        for name, cmd_args in _steps(args.issues, args.skip_data_update):
            result = _run_step(name, cmd_args)
            results.append(result)
            if not result["ok"]:
                summary = {"status": "failed", "failed_step": name, "results": results}
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                return 1

    published = _publish_outputs()
    summary = {"status": "success", "results": results, "archive": published}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
