#!/usr/bin/env python3
"""Refit derivative artifacts and regenerate the live GBM mainline.

This task is intentionally narrower than ``full_refresh``:

1. refit base events, residual memory, and policy rows;
2. run live GBM forecast against the newly-published policy rows.

The second step writes to the stable live forecast production directory so the dashboard
shows the refreshed mainline on the next page load.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.run_progress import write_progress  # noqa: E402

TOTAL_STEPS = 2
LIVE_FORECAST_OUTPUT_DIR = ROOT / "reports" / "experiments" / "live_forecast"


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8:replace"
    return env


def _print_tail(text: str, limit: int, empty_label: str) -> None:
    print(text[-limit:] if text else empty_label)


def _run_step(name: str, cmd: list[str], log_path: Path, timeout_sec: int) -> dict:
    started = time.time()
    print(f"\n========== [{name}] ==========")
    print(f"$ {' '.join(cmd)}")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n========== {_now()} step={name} ==========\n")
        fh.write(f"$ {' '.join(cmd)}\n")
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_child_env(),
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
    _print_tail(result.stdout, 800, "(no stdout)")
    if result.returncode != 0:
        _print_tail(result.stderr, 1500, "(no stderr)")
    return {
        "step": name,
        "cmd": cmd,
        "exit_code": result.returncode,
        "elapsed_seconds": round(elapsed, 1),
        "ok": result.returncode == 0,
    }


def _live_forecast_summary() -> dict:
    daily_path = LIVE_FORECAST_OUTPUT_DIR / "daily_forecast.json"
    live_path = LIVE_FORECAST_OUTPUT_DIR / "live_forecast.json"
    if not daily_path.exists() or not live_path.exists():
        raise FileNotFoundError(
            f"live forecast outputs missing: {daily_path} / {live_path}"
        )
    daily = json.loads(daily_path.read_text(encoding="utf-8"))
    live = json.loads(live_path.read_text(encoding="utf-8"))
    main = (live.get("portfolio") or {}).get("main") or []
    first = main[0] if main else daily.get("main") or {}
    return {
        "target_period": daily.get("target_period") or live.get("target_period"),
        "candidate_pool_size": live.get("candidate_pool_size"),
        "training_pairs": live.get("training_pairs"),
        "main_ticket": first.get("ticket") or [],
        "main_score": first.get("verifier_score"),
        "main_ticket_count": len(main),
        "live_forecast_output_dir": str(LIVE_FORECAST_OUTPUT_DIR),
    }


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Derivative artifacts + live GBM mainline refresh")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "mainline_derivative_refresh.log"
    summary_path = args.output_dir / "mainline_derivative_refresh_summary.json"

    started = time.time()
    steps: list[dict] = []
    failed: str | None = None

    write_progress(args.output_dir, step=1, total=TOTAL_STEPS, label="T3 派生产物重拟合")
    derivative_dir = args.output_dir / "_derivative"
    steps.append(_run_step(
        "derivative_refresh",
        ["python", "scripts/run_derivative_refresh.py", "--output-dir", str(derivative_dir)],
        log_path,
        timeout_sec=3000,
    ))
    if not steps[-1]["ok"]:
        failed = steps[-1]["step"]

    if not failed:
        write_progress(args.output_dir, step=2, total=TOTAL_STEPS, label="live GBM 主线推理")
        steps.append(_run_step(
            "live_gbm_mainline_predict",
            [
                "python",
                "scripts/run_live_gbm_forecast.py",
                "--output-dir",
                str(LIVE_FORECAST_OUTPUT_DIR),
            ],
            log_path,
            timeout_sec=1800,
        ))
        if not steps[-1]["ok"]:
            failed = steps[-1]["step"]

    write_progress(
        args.output_dir,
        step=TOTAL_STEPS,
        total=TOTAL_STEPS,
        label=f"失败：{failed}" if failed else "基础模型与主线刷新完成",
        phase="failed" if failed else "done",
    )
    payload = {
        "kind": "refresh_mainline_derivatives",
        "started_at": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(timespec="seconds"),
        "finished_at": _now(),
        "elapsed_seconds": round(time.time() - started, 1),
        "status": "failed" if failed else "success",
        "failed_step": failed,
        "steps": steps,
        "derivative_summary": str(derivative_dir / "derivative_pipeline_summary.json"),
        "mainline": {} if failed else _live_forecast_summary(),
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] summary: {summary_path}")
    if failed:
        print(f"[FAIL] {failed}")
        return 1
    print("[OK] refreshed derivative artifacts and live GBM mainline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
