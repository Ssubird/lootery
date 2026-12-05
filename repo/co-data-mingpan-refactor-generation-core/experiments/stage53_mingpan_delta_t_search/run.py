"""Stage53 — Phase 1: Δt 偏移命盘超参 null falsification gate.

Hypothesis (user 2026-05-24): 把 target 期的"虚构生辰"重定义为 real_date + Δt 天，
从而改变 mingpan_line 的 energy_signature → 同盘历史样本集变 → pool12 变。
如果存在某个 Δt 在 OOS holdout 上 avg_hit 显著超过 random Δt null 分布 95-th percentile，
说明命盘超参搜索有真信号；否则该方向被加入 run_guard 永久锁定。

Design:
  - holdout: last 240 settled 期
  - Δt grid: {0, 1, …, 365} (60 甲子有 6 个完整循环)
  - null  :  N=1000 个 random Δt ~ Uniform[0, 18250] (50 年 ≈ 304 甲子周期)
  - metric:  avg_hit = mean(|pool12 ∩ actual_20|) on holdout (baseline=3.0)
  - PASS  :  best_Δt avg_hit > 95-th percentile of null distribution

mingpan_line 算法严格复刻 src/co_data_mingpan/sources/native.py 的常量与规则
（MINGPAN_*_WEIGHT、RECENT_BASE_WEIGHT、RECENT_WINDOW），但用 numpy 向量化加速。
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
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# 与 src/co_data_mingpan/sources/native.py 一致的常量(must mirror to stay comparable)
MINGPAN_DAILY_MUTAGEN_WEIGHT = 2.0
MINGPAN_HOURLY_MUTAGEN_WEIGHT = 1.4
MINGPAN_DAILY_STEM_WEIGHT = 1.0
MINGPAN_DAILY_BRANCH_WEIGHT = 0.7
MINGPAN_HOURLY_STEM_WEIGHT = 0.6
MINGPAN_HOURLY_BRANCH_WEIGHT = 0.4
RECENT_BASE_WEIGHT = 0.25
RECENT_WINDOW = 24

GAN = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")
ZHI = ("子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥")
SEXAGENARY: tuple[tuple[str, str], ...] = tuple((GAN[i % 10], ZHI[i % 12]) for i in range(60))
SEXAGENARY_INDEX: dict[tuple[str, str], int] = {p: i for i, p in enumerate(SEXAGENARY)}

KENO8_N = 80
POOL_SIZE = 12
HOLDOUT_SIZE = 240

log = logging.getLogger("stage53")


@dataclass(frozen=True)
class Stage53Config:
    predict_data_path: Path
    output_dir: Path
    delta_t_grid: tuple[int, ...]
    n_null: int
    null_delta_max: int
    holdout_size: int
    seed: int


@dataclass(frozen=True)
class EnergyLookup:
    """daily_pillar_idx (0..59) → fully reconstructed energy signature."""
    daily_stem: tuple[str, ...]
    daily_branch: tuple[str, ...]
    daily_mutagen: tuple[frozenset, ...]
    hourly_stem: tuple[str, ...]
    hourly_branch: tuple[str, ...]
    hourly_mutagen: tuple[frozenset, ...]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage53 Phase 1 — Δt mingpan null falsification gate")
    parser.add_argument("--predict-data", type=Path,
                        default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "reports" / "experiments" / "v87_stage53_mingpan_delta_t_search")
    parser.add_argument("--delta-max", type=int, default=365)
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--null-delta-max", type=int, default=18250)
    parser.add_argument("--holdout-size", type=int, default=HOLDOUT_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = Stage53Config(
        predict_data_path=args.predict_data,
        output_dir=args.output_dir,
        delta_t_grid=tuple(range(args.delta_max + 1)),
        n_null=args.n_null,
        null_delta_max=args.null_delta_max,
        holdout_size=args.holdout_size,
        seed=args.seed,
    )
    payload = run(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    out = config.output_dir / "stage53_phase1_report.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _print_summary(payload, out)
    return 0


def run(config: Stage53Config) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.time()
    settled = _load_settled(config.predict_data_path, config.holdout_size)
    pillar_idx = np.array([_sexagenary_idx(r) for r in settled], dtype=np.int32)
    actual = _build_actual_matrix(settled)
    energy_lookup = _build_energy_lookup(settled)
    pillar_weight = _compute_pillar_weight_matrix(energy_lookup)
    cum_count = _build_cum_count(pillar_idx, actual)
    recent_scores = _build_recent_scores(actual)

    grid_results = _evaluate_delta_grid(
        list(config.delta_t_grid), pillar_idx, pillar_weight, cum_count, recent_scores, actual, config.holdout_size,
    )
    rng = np.random.default_rng(config.seed)
    null_deltas = rng.integers(0, config.null_delta_max + 1, size=config.n_null).tolist()
    null_results = _evaluate_delta_grid(
        null_deltas, pillar_idx, pillar_weight, cum_count, recent_scores, actual, config.holdout_size,
    )

    return _assemble_report(
        config=config,
        settled=settled,
        grid_results=grid_results,
        null_results=null_results,
        started_at=started_at,
        elapsed=time.time() - started,
    )


def _load_settled(path: Path, holdout_size: int) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    settled = [r for r in rows if r.get("numbers")]
    if len(settled) < holdout_size + 60:
        raise ValueError(f"too few settled rows ({len(settled)}) for holdout={holdout_size}")
    return settled


def _sexagenary_idx(row: dict) -> int:
    de = row["daily_energy"]
    return SEXAGENARY_INDEX[(de["stem"], de["branch"])]


def _build_actual_matrix(settled: list[dict]) -> np.ndarray:
    matrix = np.zeros((len(settled), KENO8_N), dtype=bool)
    for i, r in enumerate(settled):
        for num in r["numbers"]:
            matrix[i, num - 1] = True
    return matrix


def _build_energy_lookup(settled: list[dict]) -> EnergyLookup:
    seen: dict[int, dict[str, Any]] = {}
    for r in settled:
        idx = _sexagenary_idx(r)
        if idx in seen:
            continue
        de, he = r["daily_energy"], r["hourly_energy"]
        seen[idx] = {
            "daily_stem": de["stem"], "daily_branch": de["branch"],
            "daily_mutagen": frozenset(de["mutagen"]),
            "hourly_stem": he["stem"], "hourly_branch": he["branch"],
            "hourly_mutagen": frozenset(he["mutagen"]),
        }
        if len(seen) == 60:
            break
    if len(seen) != 60:
        raise ValueError(f"history covers only {len(seen)}/60 day pillars; cannot run Δt search")
    return EnergyLookup(
        daily_stem=tuple(seen[i]["daily_stem"] for i in range(60)),
        daily_branch=tuple(seen[i]["daily_branch"] for i in range(60)),
        daily_mutagen=tuple(seen[i]["daily_mutagen"] for i in range(60)),
        hourly_stem=tuple(seen[i]["hourly_stem"] for i in range(60)),
        hourly_branch=tuple(seen[i]["hourly_branch"] for i in range(60)),
        hourly_mutagen=tuple(seen[i]["hourly_mutagen"] for i in range(60)),
    )


def _compute_pillar_weight_matrix(lookup: EnergyLookup) -> np.ndarray:
    """W[t, h] = mingpan row weight (same formula as native.mingpan_row_weight)."""
    W = np.zeros((60, 60), dtype=np.float64)
    for t in range(60):
        for h in range(60):
            W[t, h] = (
                MINGPAN_DAILY_MUTAGEN_WEIGHT * len(lookup.daily_mutagen[t] & lookup.daily_mutagen[h])
                + MINGPAN_HOURLY_MUTAGEN_WEIGHT * len(lookup.hourly_mutagen[t] & lookup.hourly_mutagen[h])
                + (MINGPAN_DAILY_STEM_WEIGHT if lookup.daily_stem[t] == lookup.daily_stem[h] else 0.0)
                + (MINGPAN_DAILY_BRANCH_WEIGHT if lookup.daily_branch[t] == lookup.daily_branch[h] else 0.0)
                + (MINGPAN_HOURLY_STEM_WEIGHT if lookup.hourly_stem[t] == lookup.hourly_stem[h] else 0.0)
                + (MINGPAN_HOURLY_BRANCH_WEIGHT if lookup.hourly_branch[t] == lookup.hourly_branch[h] else 0.0)
            )
    return W


def _build_cum_count(pillar_idx_seq: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """cum_count[k] (60, 80) = number-frequency-by-pillar using rows[:k]."""
    N = len(pillar_idx_seq)
    cum = np.zeros((N + 1, 60, KENO8_N), dtype=np.int32)
    for k in range(N):
        cum[k + 1] = cum[k]
        cum[k + 1, pillar_idx_seq[k]] += actual[k]
    return cum


def _build_recent_scores(actual: np.ndarray) -> np.ndarray:
    """recent[k] (80,) for using rows[:k] — mirrors native.add_recent_scores; target-independent."""
    N = len(actual)
    out = np.zeros((N + 1, KENO8_N), dtype=np.float64)
    for k in range(1, N + 1):
        start = max(0, k - RECENT_WINDOW)
        sliced = actual[start:k]
        if sliced.shape[0] == 0:
            continue
        idx = np.arange(start, k)
        # distance d = k - i (i.e., 1 for most recent); weight = base * (WINDOW - d + 1)
        weights = RECENT_BASE_WEIGHT * (RECENT_WINDOW + idx - k + 1)
        out[k] = (weights[:, None] * sliced.astype(np.float64)).sum(axis=0)
    return out


def _evaluate_delta_grid(
    delta_ts: list[int],
    pillar_idx_seq: np.ndarray,
    pillar_weight: np.ndarray,
    cum_count: np.ndarray,
    recent_scores: np.ndarray,
    actual_matrix: np.ndarray,
    holdout_size: int,
) -> dict[str, list[float]]:
    N = len(pillar_idx_seq)
    holdout_start = N - holdout_size
    holdout_idx = np.arange(holdout_start, N)
    holdout_pillars = pillar_idx_seq[holdout_idx]
    actual_h = actual_matrix[holdout_idx]
    cum_h = cum_count[holdout_idx]       # shape (H, 60, 80) — cumcount BEFORE each holdout period
    recent_h = recent_scores[holdout_idx]  # shape (H, 80)

    avg_list, ge4_list, ge5_list = [], [], []
    for delta_t in delta_ts:
        virtual_pillars = (holdout_pillars + delta_t) % 60
        w_rows = pillar_weight[virtual_pillars]  # (H, 60)
        # einsum: scores[h, n] = sum_p w_rows[h, p] * cum_h[h, p, n]
        scores = np.einsum("hp,hpn->hn", w_rows, cum_h.astype(np.float64)) + recent_h
        top12 = np.argpartition(-scores, POOL_SIZE - 1, axis=1)[:, :POOL_SIZE]
        # gather hits
        row_idx = np.arange(scores.shape[0])[:, None]
        hits = actual_h[row_idx, top12].sum(axis=1)
        avg_list.append(float(hits.mean()))
        ge4_list.append(float((hits >= 4).mean()))
        ge5_list.append(float((hits >= 5).mean()))
    return {"avg_hit": avg_list, "ge4_rate": ge4_list, "ge5_rate": ge5_list}


def _assemble_report(
    config: Stage53Config,
    settled: list[dict],
    grid_results: dict[str, list[float]],
    null_results: dict[str, list[float]],
    started_at: str,
    elapsed: float,
) -> dict[str, Any]:
    avg_grid = np.array(grid_results["avg_hit"])
    best_idx = int(np.argmax(avg_grid))
    best_delta_t = config.delta_t_grid[best_idx]
    best_avg = float(avg_grid[best_idx])

    null_avg = np.array(null_results["avg_hit"])
    null_mean = float(null_avg.mean())
    null_std = float(null_avg.std(ddof=1))
    null_p95 = float(np.percentile(null_avg, 95))
    pct_in_null = float((null_avg < best_avg).mean() * 100.0)

    # 真实自由度：60 甲子周期 — Δt mod 60 决定 mingpan 配置
    distinct_pillar_offsets = int(len(set(d % 60 for d in config.delta_t_grid)))
    z_score = (best_avg - null_mean) / null_std if null_std > 0 else 0.0

    # 严格判定：z<2.0 视为不显著（selection bias 容易达到 1-2σ）
    pass_strict = z_score >= 2.0
    pass_lenient = best_avg > null_p95
    verdict = "PASS" if pass_strict else "FAIL_FALSIFIED"

    return {
        "stage": "stage53_mingpan_delta_t_search",
        "phase": "phase1_null_falsification_gate",
        "schema_version": "1.0",
        "generated_at": started_at,
        "elapsed_seconds": round(elapsed, 3),
        "config": _config_block(config),
        "data_scope": _scope_block(settled, config.holdout_size),
        "best_delta_t": int(best_delta_t),
        "best_avg_hit": best_avg,
        "best_ge4_rate": float(grid_results["ge4_rate"][best_idx]),
        "best_ge5_rate": float(grid_results["ge5_rate"][best_idx]),
        "best_percentile_in_null": pct_in_null,
        "best_z_score": float(z_score),
        "best_minus_null_max_avg_hit": float(best_avg - float(null_avg.max())),
        "effective_search_space": {
            "delta_t_grid_size": len(config.delta_t_grid),
            "distinct_pillar_offsets_mod60": distinct_pillar_offsets,
            "note": "60 甲子日柱循环 — Δt mod 60 决定 mingpan 配置，超过 60 个 Δt 是冗余",
        },
        "null_summary": _summary_block(null_avg),
        "baseline_delta_t_0": _delta_t_row(0, grid_results, config.delta_t_grid),
        "top10_delta_t": _top_n(config.delta_t_grid, grid_results, 10),
        "verdict": verdict,
        "pass_gate": pass_strict,
        "pass_gate_lenient_p95": pass_lenient,
        "gate_rule_strict": "z_score >= 2.0 (selection bias 在 1-2σ 范围内容易出现)",
        "gate_rule_lenient": "best avg_hit > 95-th percentile of null distribution",
        "next_action": (
            "Phase 2 walk-forward stability (4 folds) + Phase 3 paired bootstrap"
            if pass_strict
            else "Register family='mingpan_param_search_delta_t' in run_guard._FALSIFIED + write docs/stage53_mingpan_delta_t_falsification.md"
        ),
    }


def _config_block(config: Stage53Config) -> dict[str, Any]:
    return {
        "predict_data_path": str(config.predict_data_path),
        "delta_t_grid_size": len(config.delta_t_grid),
        "delta_t_grid_max": max(config.delta_t_grid),
        "n_null": config.n_null,
        "null_delta_max": config.null_delta_max,
        "holdout_size": config.holdout_size,
        "seed": config.seed,
    }


def _scope_block(settled: list[dict], holdout_size: int) -> dict[str, Any]:
    return {
        "n_settled_periods": len(settled),
        "first_period": str(settled[0].get("period")),
        "last_settled_period": str(settled[-1].get("period")),
        "holdout_first_period": str(settled[-holdout_size].get("period")),
        "holdout_last_period": str(settled[-1].get("period")),
    }


def _summary_block(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p5": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def _delta_t_row(delta_t: int, results: dict[str, list[float]], grid: tuple[int, ...]) -> dict[str, float]:
    idx = grid.index(delta_t)
    return {
        "delta_t": delta_t,
        "avg_hit": results["avg_hit"][idx],
        "ge4_rate": results["ge4_rate"][idx],
        "ge5_rate": results["ge5_rate"][idx],
    }


def _top_n(grid: tuple[int, ...], results: dict[str, list[float]], n: int) -> list[dict[str, Any]]:
    order = np.argsort(-np.array(results["avg_hit"]))[:n]
    return [
        {
            "rank": i + 1,
            "delta_t": int(grid[idx]),
            "avg_hit": float(results["avg_hit"][idx]),
            "ge4_rate": float(results["ge4_rate"][idx]),
            "ge5_rate": float(results["ge5_rate"][idx]),
        }
        for i, idx in enumerate(order)
    ]


def _print_summary(payload: dict[str, Any], path: Path) -> None:
    s = payload["null_summary"]
    print(f"[stage53] holdout: last {payload['config']['holdout_size']} periods "
          f"({payload['data_scope']['holdout_first_period']} → {payload['data_scope']['holdout_last_period']})")
    print(f"[stage53] elapsed: {payload['elapsed_seconds']:.1f}s")
    print(f"[stage53] effective search space: {payload['effective_search_space']['delta_t_grid_size']} Δt → "
          f"{payload['effective_search_space']['distinct_pillar_offsets_mod60']} distinct mingpan configs (60 甲子周期)")
    print(f"[stage53] baseline (Δt=0): avg_hit={payload['baseline_delta_t_0']['avg_hit']:.4f}")
    print(f"[stage53] best Δt = {payload['best_delta_t']}  avg_hit = {payload['best_avg_hit']:.4f}  "
          f"ge4={payload['best_ge4_rate']:.4f}  ge5={payload['best_ge5_rate']:.4f}")
    print(f"[stage53] null distribution: mean={s['mean']:.4f}  std={s['std']:.4f}  "
          f"p50={s['p50']:.4f}  p95={s['p95']:.4f}  p99={s['p99']:.4f}  max={s['max']:.4f}")
    print(f"[stage53] best vs null max: Δavg={payload['best_minus_null_max_avg_hit']:+.4f}  "
          f"z-score={payload['best_z_score']:.2f}σ  percentile={payload['best_percentile_in_null']:.1f}%")
    print(f"[stage53] gate (strict z>=2σ): {'PASS' if payload['pass_gate'] else 'FAIL'}  "
          f"| gate (lenient p95): {'PASS' if payload['pass_gate_lenient_p95'] else 'FAIL'}")
    print(f"[stage53] VERDICT: {payload['verdict']}  →  {payload['next_action']}")
    print(f"[stage53] wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
