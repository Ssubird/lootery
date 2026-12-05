#!/usr/bin/env python3
"""Derivative refresh chain: base events -> residual memory -> policy rows.

这条链是 **derivative refresh (refit)**，不会重训 LotteryGPT 核心 checkpoint，只重拟合消费最新历史的下游派生产物
(base events / residual memory / policy rows)。真正的核心重训走
``scripts/run_core_retrain.py``, 产物落 challenger 槽位, T4 手动 promote。

完成后 live GBM forecast 的 verifier 训练数据会吃到 history 最新一期，
从而真正变化（不再卡在静态 policy rows 文件上）。

⚠ 注意：
  1. 2026-07-11 实测约 92 秒；耗时以机器和数据规模为准
  2. 三步必须按顺序串行，前一步输出是后一步输入
  3. 失败立即 abort，但已生成产物保留供 debug
  4. 输出目录命名带日期戳 v54_<DATE> / v55b_<DATE> / v57b_<DATE>，旧产物不覆盖
  5. P0-3: 成功后把三个产物显式发布到 reports/experiments/pointers/*.json（content_sha
     校验 + os.replace 原子写），live GBM forecast/freshness 一律走指针解析，不再按 mtime 猜目录
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.artifact_pointer import build_pointer, publish  # noqa: E402
from co_data_mingpan.run_progress import write_progress  # noqa: E402  (needs ROOT/src on path)

DATE_STAMP = datetime.now(timezone.utc).strftime("%Y%m%d")
TOTAL_REFRESH_STEPS = 3
POINTER_DIR = ROOT / "reports" / "experiments" / "pointers"


@dataclass(frozen=True)
class RefreshPaths:
    output_dir: Path
    log_path: Path
    summary_path: Path
    base_events_dir: Path
    residual_memory_dir: Path
    policy_rows_dir: Path


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8:replace"
    return env


def _project_python(root: Path = ROOT) -> str:
    candidates = (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        f"project virtual environment is missing under {root / '.venv'}; "
        "run scripts/setup_project_env.ps1 before derivative refresh"
    )


def _print_tail(text: str, limit: int, empty_label: str) -> None:
    print(text[-limit:] if text else empty_label)


def _run(name: str, cmd: list[str], log_path: Path) -> dict:
    started = time.time()
    print(f"\n========== [{name}] {' '.join(cmd[:4])}... ==========")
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
        timeout=2700,
    )
    elapsed = time.time() - started
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"--- stdout (exit={result.returncode}, {elapsed:.1f}s) ---\n")
        fh.write(result.stdout)
        if result.stderr:
            fh.write("--- stderr ---\n")
            fh.write(result.stderr)
    _print_tail(result.stdout, 800, "(no stdout)")
    if result.stderr and result.returncode != 0:
        print("STDERR:", end=" ")
        _print_tail(result.stderr, 1500, "(no stderr)")
    return {
        "step": name,
        "cmd": cmd,
        "exit_code": result.returncode,
        "elapsed_seconds": round(elapsed, 1),
        "ok": result.returncode == 0,
    }


def _history_max_period() -> str:
    history_path = ROOT / "data" / "raw" / "keno8_history.json"
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    periods = [str(row.get("period") or "") for row in payload if isinstance(row, dict) and row.get("period")]
    if not periods:
        raise ValueError(f"no periods found in history file: {history_path}")
    return max(periods, key=int)


def _publish_pointers(artifact_paths: dict[str, Path], *, trained_through: str) -> dict[str, str]:
    """Atomically publish one pointer per derivative component. Hash mismatch or a
    missing artifact surfaces here as an exception — no partial-success hiding."""
    published: dict[str, str] = {}
    for component, artifact_path in artifact_paths.items():
        pointer = build_pointer(
            component,
            artifact_path=artifact_path,
            root=ROOT,
            trained_through=trained_through,
            update_type="refit",
        )
        target = publish(pointer, pointer_dir=POINTER_DIR)
        published[component] = str(target)
        print(f"[OK] pointer {component}: {target} (sha={pointer.content_sha[:12]}…)")
    return published


def _refresh_paths(output_dir: Path, date_stamp: str) -> RefreshPaths:
    experiments_dir = ROOT / "reports" / "experiments"
    return RefreshPaths(
        output_dir=output_dir,
        log_path=output_dir / "derivative_pipeline.log",
        summary_path=output_dir / "derivative_pipeline_summary.json",
        base_events_dir=experiments_dir / f"base_events_{date_stamp}",
        residual_memory_dir=experiments_dir / f"residual_memory_{date_stamp}",
        policy_rows_dir=experiments_dir / f"policy_rows_{date_stamp}",
    )


def _execute_refresh(paths: RefreshPaths) -> tuple[list[dict], str | None, dict[str, str]]:
    results: list[dict] = []
    steps = (
        ("emit_base_events", "base events", _base_events_command(paths)),
        ("build_residual_memory", "residual memory", _residual_memory_command(paths)),
        ("build_policy_rows", "policy rows", _policy_rows_command(paths)),
    )
    for index, (name, label, command) in enumerate(steps, start=1):
        write_progress(paths.output_dir, step=index, total=TOTAL_REFRESH_STEPS, label=label)
        result = _run(name, command, paths.log_path)
        results.append(result)
        if not result["ok"]:
            return results, str(result["step"]), {}
    try:
        published = _publish_pointers(
            {
                "base_events": paths.base_events_dir / "gpt_data_validation_report.json",
                "residual_memory": paths.residual_memory_dir / "residual_memory.json",
                "policy_rows": paths.policy_rows_dir / "policy_rows.json",
            },
            trained_through=_history_max_period(),
        )
    except (OSError, ValueError) as exc:
        failure = f"publish_pointer: {exc}"
        print(f"[FAIL] pointer publish failed: {exc}")
        return results, failure, {}
    return results, None, published


def _base_events_command(paths: RefreshPaths) -> list[str]:
    # The optional table_source branch depends on a retired in-context checkpoint.
    # Keep the production chain on the current LotteryGPT/source-gate candidates
    # when that legacy auxiliary artifact is absent.
    return [
        _project_python(),
        "experiments/base_events_producer/run.py",
        "--output-dir",
        str(paths.base_events_dir),
        "--skip-table-source",
    ]


def _residual_memory_command(paths: RefreshPaths) -> list[str]:
    return [
        _project_python(),
        "experiments/residual_memory_producer/run.py",
        "--validation-report",
        str(paths.base_events_dir / "gpt_data_validation_report.json"),
        "--candidate-cache",
        str(paths.base_events_dir / "ranking_candidate_cache.json"),
        "--candidate",
        "gpt_data",
        "--output-dir",
        str(paths.residual_memory_dir),
    ]


def _policy_rows_command(paths: RefreshPaths) -> list[str]:
    return [
        _project_python(),
        "experiments/policy_rows_producer/run.py",
        "--residual-memory",
        str(paths.residual_memory_dir / "residual_memory.json"),
        "--candidate-cache",
        str(paths.base_events_dir / "ranking_candidate_cache.json"),
        "--output-dir",
        str(paths.policy_rows_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Derivative refresh chain (base events -> residual memory -> policy rows)")
    parser.add_argument("--output-dir", type=Path, required=True, help="任务沙盒，pipeline.log 写到这里")
    parser.add_argument("--date-stamp", default=DATE_STAMP, help="产物目录日期戳 (默认 UTC 今日)")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = _refresh_paths(args.output_dir, args.date_stamp)
    started = time.time()
    results, failed, published = _execute_refresh(paths)

    write_progress(
        args.output_dir,
        step=TOTAL_REFRESH_STEPS,
        total=TOTAL_REFRESH_STEPS,
        label=f"失败：{failed}" if failed else "全部完成",
        phase="failed" if failed else "done",
    )
    elapsed_total = time.time() - started
    payload = {
        "kind": "derivative_refresh_chain",
        "date_stamp": args.date_stamp,
        "started_at": datetime.fromtimestamp(time.time() - elapsed_total, tz=timezone.utc).isoformat(timespec="seconds"),
        "finished_at": _now(),
        "elapsed_seconds": round(elapsed_total, 1),
        "status": "failed" if failed else "success",
        "failed_step": failed,
        "results": results,
        "outputs": {
            "base_events_dir": str(paths.base_events_dir),
            "residual_memory_dir": str(paths.residual_memory_dir),
            "policy_rows_dir": str(paths.policy_rows_dir),
        },
        "pointers": published,
        "next_action": (
            "无需手改：live GBM forecast/freshness 从 reports/experiments/pointers/*.json 显式解析"
            f"（policy_rows -> {paths.policy_rows_dir}/policy_rows.json）"
        ),
    }
    paths.summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] derivative refresh summary: {paths.summary_path}")
    print(f"[OK] total elapsed: {elapsed_total:.1f}s")
    if failed:
        print(f"[FAIL] step '{failed}' failed; subsequent steps skipped")
        return 1
    print("[OK] 指针已发布，下游经 reports/experiments/pointers/*.json 消费：")
    for component, target in published.items():
        print(f"     {component}: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
