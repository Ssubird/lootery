#!/usr/bin/env python3
"""T4 core retrain: 真正重训 LotteryGPT，产物只进 challenger 槽位。

与 ``run_derivative_refresh.py`` 的分工:
  - derivative refresh (T3): 重拟合消费最新历史的下游派生产物 (base_events /
    residual memory / policy rows), 不动核心 checkpoint, 自动发布指针。
  - core retrain (T4, 本脚本): 从零训练 LotteryGPT 核心模型, checkpoint 写到
    ``models/challenger/``, 并在 registry 登记 shadow candidate。**绝不**自动替换
    生产 —— promote 是 T4 既定纪律, 永远 manual (见
    MEMORY: model_lifecycle_4_tier_cache)。

失败即中断, 不写半个 checkpoint; 已登记 shadow 前的训练产物保留供 debug。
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

from co_data_mingpan import registry  # noqa: E402

CHALLENGER_DIR = ROOT / "models" / "challenger"
CORE_COMPONENT = "lotterygpt_core"
LEGACY_CHECKPOINT_FILENAME = "stage1_lottery_gpt_model.pt"
TRAIN_TIMEOUT_SECONDS = 6 * 3600


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _history_max_period() -> str:
    history_path = ROOT / "data" / "raw" / "keno8_history.json"
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    periods = [str(row.get("period") or "") for row in payload if isinstance(row, dict) and row.get("period")]
    if not periods:
        raise ValueError(f"no periods found in history file: {history_path}")
    return max(periods, key=int)


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8:replace"
    return env


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="T4 core retrain of LotteryGPT -> challenger slot (manual promote)"
    )
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"challenger 沙盒 (默认 {CHALLENGER_DIR}/<UTC日期戳>)")
    parser.add_argument("--epochs", type=int, default=None, help="透传给 stage1 (默认用其自带 profile)")
    parser.add_argument("--date-stamp", default=datetime.now(timezone.utc).strftime("%Y%m%d"))
    args = parser.parse_args(argv)

    output_dir = args.output_dir or (CHALLENGER_DIR / f"core_retrain_{args.date_stamp}")
    if (output_dir / LEGACY_CHECKPOINT_FILENAME).exists():
        raise FileExistsError(f"challenger slot already has a checkpoint: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "experiments/stage1_lottery_gpt/run.py",
        "--output-dir", str(output_dir),
    ]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]

    started = time.time()
    print(f"[INFO] {_now()} core retrain → challenger: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_child_env(),
        timeout=TRAIN_TIMEOUT_SECONDS,
    )
    elapsed = time.time() - started

    summary = {
        "kind": "core_retrain",
        "date_stamp": args.date_stamp,
        "started_at": datetime.fromtimestamp(started, tz=timezone.utc).isoformat(timespec="seconds"),
        "finished_at": _now(),
        "elapsed_seconds": round(elapsed, 1),
        "status": "success" if result.returncode == 0 else "failed",
        "exit_code": result.returncode,
        "challenger_dir": str(output_dir),
        "promotion": "manual — T4 纪律: checkpoint 只进 challenger, 不自动替换生产",
    }

    if result.returncode != 0:
        summary_path = output_dir / "core_retrain_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[FAIL] core retrain exit={result.returncode}; 产物保留在 {output_dir} 供 debug")
        return 1

    checkpoint = output_dir / LEGACY_CHECKPOINT_FILENAME
    if not checkpoint.exists():
        raise FileNotFoundError(f"训练 exit=0 但 checkpoint 缺失: {checkpoint}")

    trained_through = _history_max_period()
    candidate_id = f"core_retrain_{args.date_stamp}"
    registry.add_shadow_candidate(
        candidate_id,
        CORE_COMPONENT,
        first_shadow_period=trained_through,
        note=f"T4 core retrain checkpoint at {checkpoint}; manual promote only",
    )
    summary["trained_through"] = trained_through
    summary["shadow_candidate_id"] = candidate_id
    summary_path = output_dir / "core_retrain_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] checkpoint (challenger, 未 promote): {checkpoint}")
    print(f"[OK] shadow candidate registered: {candidate_id} (trained_through={trained_through})")
    print(f"[OK] summary: {summary_path}")
    print("[OK] 下一步是 T4 manual: 对比生产 checkpoint, 人工拍板后 promote")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
