"""Stage54 — Phase 1: 跨彩种 RNG 相关性 null falsification gate.

Hypothesis (user 2026-05-24): 同发行机构（中福彩中心）的多个彩种在同日开奖时
是否共享 RNG state，留下跨彩种 number-level cross-correlation。

Physical prior (调研结论，docs/stage54_cross_lottery_falsification.md §1):
  - 4 个彩种全部机械摇号 + 物理实物球 + 全程视频监控 + 公证员双组监督
  - kl8/ssq: 法国 Ryo-Catteau Stresa 双盘搅拌式
  - 3D:      法国 AKANIS Topaze 吹气式 (不同厂商/不同原理)
  - 7lc:     法国 Ryo-Catteau Ipomee 双盘搅拌式
  - 4 套球完全不同 (球数/材料/重量/直径) + 不同时段 + 不同机器
  - 物理 prior < 0.1%

Design:
  对每对 (kl8, other) 在同日开奖对上算 cross-correlation matrix
    C[i, j] = corr(I_kl8[:, i], I_other[:, j])  over N same-day pairs
  bootstrap null: shuffle one side's dates, redo 1000 次 → null max|C| 分布
  PASS 标准: observed max|C| > 95-th percentile of null max|C|

Indicator encoding (set membership):
  kl8 (1-80):  80-d boolean
  ssq:         49-d (red 1-33 + blue 1-16 concat)
  3d (0-9):    10-d boolean (3 digits as set, ignore repeats)
  7lc (1-30):  30-d boolean (main 7 + special 1, all in [1,30])
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("stage54")

# --- universe sizes (encoding fixed per lottery) ---
KL8_DIM = 80
SSQ_DIM = 49   # 33 red + 16 blue
THREED_DIM = 10
SEVENLC_DIM = 30


@dataclass(frozen=True)
class Stage54Config:
    data_dir: Path
    output_dir: Path
    n_bootstrap: int
    seed: int


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage54 Phase 1 — cross-lottery null falsification gate")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data" / "raw" / "cross_lottery")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "reports" / "experiments" / "v88_stage54_cross_lottery_correlation")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = Stage54Config(
        data_dir=args.data_dir, output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    payload = run(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.output_dir / "stage54_phase1_report.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _print_summary(payload, out_path)
    return 0


def run(config: Stage54Config) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.time()
    rng = np.random.default_rng(config.seed)

    lotteries = _load_all_lotteries(config.data_dir)
    pair_results = {}
    for name in ("ssq", "3d", "7lc"):
        pair_results[f"kl8_vs_{name}"] = _evaluate_pair(
            "kl8", lotteries["kl8"], name, lotteries[name], rng, config.n_bootstrap,
        )

    return _assemble_report(config, lotteries, pair_results, started_at, time.time() - started)


# ----------------------------- ingest ----------------------------------

def _load_all_lotteries(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Returns {name: {date_str: indicator_vec}}."""
    parsers: dict[str, tuple[Callable[[list[str]], np.ndarray], int]] = {
        "kl8": (_encode_kl8, KL8_DIM),
        "ssq": (_encode_ssq, SSQ_DIM),
        "3d":  (_encode_3d,  THREED_DIM),
        "7lc": (_encode_7lc, SEVENLC_DIM),
    }
    out = {}
    for name, (encoder, dim) in parsers.items():
        path = data_dir / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(path)
        out[name] = _parse_file(path, encoder, dim)
        log.info("%s: %d periods loaded (dim=%d)", name, len(out[name]), dim)
    return out


def _parse_file(path: Path, encoder: Callable[[list[str]], np.ndarray], dim: int) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        date_str = parts[1]
        try:
            vec = encoder(parts)
        except (ValueError, IndexError):
            continue
        if vec.shape[0] != dim:
            continue
        result[date_str] = vec
    return result


def _encode_kl8(parts: list[str]) -> np.ndarray:
    vec = np.zeros(KL8_DIM, dtype=np.int8)
    for s in parts[2:22]:
        n = int(s)
        if 1 <= n <= 80:
            vec[n - 1] = 1
    return vec


def _encode_ssq(parts: list[str]) -> np.ndarray:
    # red[0..32] + blue[33..48]
    vec = np.zeros(SSQ_DIM, dtype=np.int8)
    for s in parts[2:8]:
        n = int(s)
        if 1 <= n <= 33:
            vec[n - 1] = 1
    blue = int(parts[8])
    if 1 <= blue <= 16:
        vec[33 + blue - 1] = 1
    return vec


def _encode_3d(parts: list[str]) -> np.ndarray:
    vec = np.zeros(THREED_DIM, dtype=np.int8)
    for s in parts[2:5]:
        d = int(s)
        if 0 <= d <= 9:
            vec[d] = 1
    return vec


def _encode_7lc(parts: list[str]) -> np.ndarray:
    vec = np.zeros(SEVENLC_DIM, dtype=np.int8)
    for s in parts[2:9] + [parts[9]]:
        n = int(s)
        if 1 <= n <= 30:
            vec[n - 1] = 1
    return vec


# ----------------------- per-pair evaluation ---------------------------

def _evaluate_pair(
    name_a: str, data_a: dict[str, np.ndarray],
    name_b: str, data_b: dict[str, np.ndarray],
    rng: np.random.Generator, n_bootstrap: int,
) -> dict[str, Any]:
    dates_common = sorted(set(data_a) & set(data_b))
    n = len(dates_common)
    if n < 100:
        return {
            "name_a": name_a, "name_b": name_b, "n_pairs": n,
            "skip_reason": f"only {n} same-day pairs, need ≥100",
        }

    A = np.stack([data_a[d] for d in dates_common]).astype(np.float64)
    B = np.stack([data_b[d] for d in dates_common]).astype(np.float64)

    C_obs = _cross_corr_matrix(A, B)
    max_abs_obs = float(np.abs(C_obs).max())
    argmax = _argmax_2d(np.abs(C_obs))

    null_max_abs = _bootstrap_null(A, B, rng, n_bootstrap)
    null_p95 = float(np.percentile(null_max_abs, 95))
    null_p99 = float(np.percentile(null_max_abs, 99))
    pct = float((null_max_abs < max_abs_obs).mean() * 100.0)
    pass_pair = max_abs_obs > null_p95

    return {
        "name_a": name_a, "name_b": name_b,
        "n_pairs": int(n),
        "dim_a": int(A.shape[1]), "dim_b": int(B.shape[1]),
        "first_common_date": dates_common[0],
        "last_common_date": dates_common[-1],
        "max_abs_corr_observed": max_abs_obs,
        "max_corr_location": {"a_idx": int(argmax[0]), "b_idx": int(argmax[1]),
                              "signed_corr": float(C_obs[argmax])},
        "null_max_abs_summary": {
            "mean": float(null_max_abs.mean()),
            "std": float(null_max_abs.std(ddof=1)),
            "p50": float(np.percentile(null_max_abs, 50)),
            "p95": null_p95,
            "p99": null_p99,
            "max": float(null_max_abs.max()),
        },
        "observed_percentile_in_null": pct,
        "pass_gate": pass_pair,
        "verdict_pair": "PASS" if pass_pair else "FAIL_NULL",
    }


def _cross_corr_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlation between every column of A and every column of B (N rows)."""
    A_c = A - A.mean(axis=0, keepdims=True)
    B_c = B - B.mean(axis=0, keepdims=True)
    A_std = A_c.std(axis=0, ddof=1, keepdims=True)
    B_std = B_c.std(axis=0, ddof=1, keepdims=True)
    # avoid zero variance columns (e.g., a number never drawn in window)
    A_std = np.where(A_std > 0, A_std, 1.0)
    B_std = np.where(B_std > 0, B_std, 1.0)
    n = A.shape[0]
    return (A_c.T @ B_c) / ((A_std.T * B_std) * (n - 1))


def _argmax_2d(M: np.ndarray) -> tuple[int, int]:
    flat = int(np.argmax(M))
    return divmod(flat, M.shape[1])


def _bootstrap_null(A: np.ndarray, B: np.ndarray, rng: np.random.Generator, n_iter: int) -> np.ndarray:
    """Shuffle B's row order, recompute max|C|. Returns array of size n_iter."""
    out = np.empty(n_iter, dtype=np.float64)
    n = A.shape[0]
    for i in range(n_iter):
        perm = rng.permutation(n)
        out[i] = float(np.abs(_cross_corr_matrix(A, B[perm])).max())
    return out


# ----------------------------- report ----------------------------------

def _assemble_report(
    config: Stage54Config,
    lotteries: dict[str, dict[str, np.ndarray]],
    pair_results: dict[str, dict[str, Any]],
    started_at: str,
    elapsed: float,
) -> dict[str, Any]:
    any_pass = any(p.get("pass_gate") for p in pair_results.values() if "pass_gate" in p)
    return {
        "stage": "stage54_cross_lottery_correlation",
        "phase": "phase1_null_falsification_gate",
        "schema_version": "1.0",
        "generated_at": started_at,
        "elapsed_seconds": round(elapsed, 3),
        "config": {
            "data_dir": str(config.data_dir),
            "n_bootstrap": config.n_bootstrap,
            "seed": config.seed,
            "lotteries_tested": ["kl8", "ssq", "3d", "7lc"],
            "pairs": list(pair_results.keys()),
        },
        "lottery_summary": {
            name: {"n_periods": len(data),
                   "first_date": min(data) if data else None,
                   "last_date": max(data) if data else None}
            for name, data in lotteries.items()
        },
        "physical_prior_note": (
            "中福彩内部 4 彩种全部机械摇号 + 物理实物球 + 设备完全独立 "
            "(kl8/ssq: Ryo-Catteau Stresa 双盘搅拌；3D: AKANIS Topaze 吹气式；7lc: Ryo-Catteau Ipomee) "
            "+ 不同球批次 + 双组公证员监督 → cross-RNG hypothesis 物理 prior < 0.1%"
        ),
        "pair_results": pair_results,
        "verdict": "PASS" if any_pass else "FAIL_FALSIFIED",
        "pass_gate": any_pass,
        "gate_rule": "≥1 对 lottery 的 max|C| > 95-th pct of null max|C|",
        "next_action": (
            "Phase 2 chi-square independence + Phase 3 hash bit XOR"
            if any_pass
            else "Register family='cross_lottery_rng_correlation' in run_guard._FALSIFIED + write docs/stage54_cross_lottery_falsification.md"
        ),
    }


def _print_summary(payload: dict[str, Any], path: Path) -> None:
    print(f"[stage54] elapsed: {payload['elapsed_seconds']:.1f}s")
    print(f"[stage54] physical prior: {payload['physical_prior_note']}")
    for pair_key, p in payload["pair_results"].items():
        if "skip_reason" in p:
            print(f"[stage54] {pair_key}: SKIP — {p['skip_reason']}")
            continue
        s = p["null_max_abs_summary"]
        loc = p["max_corr_location"]
        print(f"[stage54] {pair_key}: n={p['n_pairs']}  dim={p['dim_a']}×{p['dim_b']}  "
              f"max|C|_obs={p['max_abs_corr_observed']:.4f} (at A[{loc['a_idx']}], B[{loc['b_idx']}], "
              f"signed={loc['signed_corr']:+.4f})")
        print(f"            null max|C|: mean={s['mean']:.4f}  p95={s['p95']:.4f}  p99={s['p99']:.4f}  max={s['max']:.4f}")
        print(f"            obs pct in null = {p['observed_percentile_in_null']:.1f}%  "
              f"→ {p['verdict_pair']}")
    print(f"[stage54] VERDICT: {payload['verdict']}  →  {payload['next_action']}")
    print(f"[stage54] wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
