"""Stage37b: ECE isotonic-calibration A/B experiment.

是干啥的：
    测试 isotonic regression post-hoc 校准能否把号码层 ECE 从 ~0.11 降到 < 0.05。
    现 daily_decision_gate 用 rank_probability_vector → ECE > 0.05 → ticket_mode=observation_only。
    我们要验证：在不重训 backbone 的前提下，post-hoc isotonic 是否有效。

实验设计（walk-forward, 无 leakage）：
    输入: v54b gpt_data validation report 的 240 期 generated_order + actual_numbers
    每期把 generated_order (80 号 ranking) 通过 rank_probability_vector 转成 80 个 raw probs

    (A) raw baseline:
        把 240 期所有 (raw_prob, label) pair 直接算 ECE
    (B) walk-forward isotonic:
        对每个评估期 P (从第 warmup=60 期开始):
          - 在 [0, P-1] 拟合 isotonic regression (raw_prob → calibrated_prob)
          - 把 P 的 80 个 raw_prob 通过 isotonic 得到 cal_prob
        累计所有评估期的 (cal_prob, label)，算 ECE

输出：
    raw_ece, calibrated_ece, lift = raw - cal
    bin-wise comparison (10 bins)
    决策建议：if cal_ece < 0.05 → 推荐接入；否则记录为无效路径

注意：
    - 不接入 production line_calibration.py
    - 不修改 daily_decision_gate
    - 实验结果决定是否接入
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression

NUMBER_COUNT = 80
DRAW_SIZE = 20
TOTAL_RANK_MASS = NUMBER_COUNT * (NUMBER_COUNT + 1) / 2.0
ECE_BINS = 10
WARMUP_PERIODS = 60


@dataclass(frozen=True)
class ECEResult:
    name: str
    period_count: int
    sample_count: int
    ece: float
    bin_table: list[dict[str, Any]]


def rank_probability_vector(ranked: Sequence[int]) -> list[float]:
    """Reproduce src/co_data_mingpan/evaluation/line_calibration.py logic."""
    probs = [0.0] * NUMBER_COUNT
    for index, number in enumerate(ranked[:NUMBER_COUNT]):
        value = int(number)
        if 1 <= value <= NUMBER_COUNT:
            rank_score = float(NUMBER_COUNT - index)
            probs[value - 1] = rank_score * float(DRAW_SIZE) / TOTAL_RANK_MASS
    return probs


def label_vector(actual: Sequence[int]) -> list[int]:
    actual_set = set(int(n) for n in actual)
    return [1 if (i + 1) in actual_set else 0 for i in range(NUMBER_COUNT)]


def compute_ece(probs: np.ndarray, labels: np.ndarray, bins: int = ECE_BINS) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(probs)
    if total == 0:
        return 0.0, []
    rows: list[dict[str, Any]] = []
    weighted_gap = 0.0
    for i in range(bins):
        left, right = float(edges[i]), float(edges[i + 1])
        if i == bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin": f"[{left:.2f},{right:.2f})", "count": 0, "conf": 0.0, "acc": 0.0, "gap": 0.0})
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        gap = abs(conf - acc)
        weighted_gap += count * gap
        rows.append({
            "bin": f"[{left:.2f},{right:.2f}]" if i == bins - 1 else f"[{left:.2f},{right:.2f})",
            "count": count, "conf": round(conf, 6), "acc": round(acc, 6), "gap": round(gap, 6),
        })
    return float(weighted_gap / total), rows


def load_periods(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    examples = report.get("recent_examples") or []
    out = []
    for ex in examples:
        ranked = ex.get("generated_order") or []
        actual = ex.get("actual_numbers") or []
        if len(ranked) != NUMBER_COUNT or len(actual) != DRAW_SIZE:
            continue
        out.append({"period": str(ex.get("period")), "ranked": list(ranked), "actual": list(actual)})
    out.sort(key=lambda r: int(r["period"]))
    return out


def raw_ece_baseline(periods: Sequence[Mapping[str, Any]]) -> ECEResult:
    all_probs: list[float] = []
    all_labels: list[int] = []
    for record in periods:
        all_probs.extend(rank_probability_vector(record["ranked"]))
        all_labels.extend(label_vector(record["actual"]))
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    ece, bin_table = compute_ece(probs, labels)
    return ECEResult(name="raw", period_count=len(periods), sample_count=len(all_probs), ece=ece, bin_table=bin_table)


def walk_forward_isotonic_ece(
    periods: Sequence[Mapping[str, Any]],
    warmup: int = WARMUP_PERIODS,
) -> ECEResult:
    if len(periods) <= warmup:
        raise ValueError(f"need >{warmup} periods, got {len(periods)}")
    history_probs: list[float] = []
    history_labels: list[int] = []
    for record in periods[:warmup]:
        history_probs.extend(rank_probability_vector(record["ranked"]))
        history_labels.extend(label_vector(record["actual"]))
    cal_probs: list[float] = []
    cal_labels: list[int] = []
    for record in periods[warmup:]:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.array(history_probs), np.array(history_labels))
        raw_probs = np.array(rank_probability_vector(record["ranked"]))
        calibrated = iso.predict(raw_probs)
        labels = label_vector(record["actual"])
        cal_probs.extend(calibrated.tolist())
        cal_labels.extend(labels)
        history_probs.extend(raw_probs.tolist())
        history_labels.extend(labels)
    probs = np.array(cal_probs)
    labels = np.array(cal_labels)
    ece, bin_table = compute_ece(probs, labels)
    return ECEResult(
        name="walk_forward_isotonic", period_count=len(periods) - warmup,
        sample_count=len(cal_probs), ece=ece, bin_table=bin_table,
    )


def raw_ece_holdout_window(periods: Sequence[Mapping[str, Any]], warmup: int = WARMUP_PERIODS) -> ECEResult:
    """Baseline ECE computed on the same holdout window as walk-forward (apples-to-apples)."""
    holdout = periods[warmup:]
    return raw_ece_baseline(holdout)._replace_name("raw_holdout") if hasattr(ECEResult, "_replace_name") else _raw_for_window(holdout, name="raw_holdout")


def _raw_for_window(periods: Sequence[Mapping[str, Any]], *, name: str) -> ECEResult:
    all_probs: list[float] = []
    all_labels: list[int] = []
    for record in periods:
        all_probs.extend(rank_probability_vector(record["ranked"]))
        all_labels.extend(label_vector(record["actual"]))
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    ece, bin_table = compute_ece(probs, labels)
    return ECEResult(name=name, period_count=len(periods), sample_count=len(all_probs), ece=ece, bin_table=bin_table)


def run(report_path: Path, output_dir: Path, *, warmup: int = WARMUP_PERIODS) -> dict[str, Any]:
    periods = load_periods(report_path)
    if len(periods) <= warmup:
        raise ValueError(f"insufficient periods: {len(periods)} <= warmup {warmup}")
    raw_all = raw_ece_baseline(periods)
    raw_holdout = _raw_for_window(periods[warmup:], name="raw_holdout")
    cal = walk_forward_isotonic_ece(periods, warmup=warmup)
    threshold = 0.05
    decision = {
        "calibrated_ece": cal.ece,
        "threshold": threshold,
        "below_threshold": bool(cal.ece < threshold),
        "improvement_vs_raw_holdout": round(raw_holdout.ece - cal.ece, 6),
        "improvement_pct": round((raw_holdout.ece - cal.ece) / raw_holdout.ece * 100, 2) if raw_holdout.ece > 0 else 0.0,
        "recommendation": _recommendation(cal.ece, raw_holdout.ece, threshold),
    }
    payload = {
        "stage": "stage37b_ece_isotonic_ab",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"source_report": str(report_path), "warmup_periods": warmup, "ece_bins": ECE_BINS},
        "raw_all_periods": _result_dict(raw_all),
        "raw_holdout_window": _result_dict(raw_holdout),
        "calibrated_holdout": _result_dict(cal),
        "decision": decision,
    }
    _write(payload, output_dir)
    return payload


def _result_dict(r: ECEResult) -> dict[str, Any]:
    return {
        "name": r.name, "period_count": r.period_count, "sample_count": r.sample_count,
        "ece": round(r.ece, 6), "bin_table": r.bin_table,
    }


def _recommendation(cal_ece: float, raw_ece: float, threshold: float) -> str:
    if cal_ece < threshold:
        return f"RECOMMEND ADOPT: cal ECE {cal_ece:.4f} < threshold {threshold}. Wire isotonic into line_calibration.py."
    if cal_ece < raw_ece * 0.7:
        return f"PARTIAL WIN: cal ECE {cal_ece:.4f} dropped >30% from raw {raw_ece:.4f} but still > threshold. Consider lowering threshold or stacking with another calibrator."
    if cal_ece < raw_ece:
        return f"WEAK SIGNAL: cal ECE {cal_ece:.4f} only marginally better than raw {raw_ece:.4f}. Not worth integrating."
    return f"NO BENEFIT: cal ECE {cal_ece:.4f} >= raw {raw_ece:.4f}. Isotonic does not help the rank-vector calibration; problem is elsewhere."


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage37b_isotonic_ab_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage37b_isotonic_ab_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    raw_all = payload["raw_all_periods"]
    raw_h = payload["raw_holdout_window"]
    cal = payload["calibrated_holdout"]
    d = payload["decision"]
    lines = [
        "# Stage37b · ECE isotonic A/B 实验报告",
        "",
        f"- 生成时间: {payload['generated_at']}",
        f"- 数据源: {payload['config']['source_report']}",
        f"- warmup: {payload['config']['warmup_periods']} 期",
        f"- ECE bins: {payload['config']['ece_bins']}",
        "",
        "## 结果对比",
        "",
        "| 方案 | 期数 | 样本数 | ECE |",
        "|---|---:|---:|---:|",
        f"| Raw (全期 240) | {raw_all['period_count']} | {raw_all['sample_count']} | **{raw_all['ece']:.4f}** |",
        f"| Raw (holdout window) | {raw_h['period_count']} | {raw_h['sample_count']} | **{raw_h['ece']:.4f}** |",
        f"| Isotonic walk-forward | {cal['period_count']} | {cal['sample_count']} | **{cal['ece']:.4f}** |",
        "",
        "## 决策",
        "",
        f"- 阈值: {d['threshold']}",
        f"- 校准后 ECE: {d['calibrated_ece']:.4f}",
        f"- 是否过阈: {'是 ✓' if d['below_threshold'] else '否 ✗'}",
        f"- 相对 raw holdout 改善: {d['improvement_vs_raw_holdout']:+.4f}  ({d['improvement_pct']:+.2f}%)",
        "",
        f"### 建议",
        f"> {d['recommendation']}",
        "",
        "## bin 表（校准后）",
        "",
        "| bin | 样本数 | 平均自信值 | 实际命中率 | gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in cal["bin_table"]:
        lines.append(f"| {row['bin']} | {row['count']} | {row['conf']:.4f} | {row['acc']:.4f} | {row['gap']:.4f} |")
    return "\n".join(lines).rstrip() + "\n"
