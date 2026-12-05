"""Stage48: Bayesian Online Changepoint Detection (BOCPD) for keno8 regime gate.

v2（2026-05-21 起）：除原 Beta-Bernoulli on overlap rate 外，新增

- Gaussian observation model（Normal-Gamma 共轭近似）
- rolling-N number-frequency entropy feature

v1 结果 (overlap + Beta-Bernoulli) 是负结果（changepoint_prob 稳定 ≈ hazard rate）。
v2 用更具区分性的 feature + 更灵活的 observation 看是否能产生有意义的 cp 序列。

是干啥的：
    维护 "current run length" (距上次 regime change 多少期) 的后验概率分布。
    每来一期新观察，根据它和当前 regime 的契合度，更新分布。
    输出每期的 changepoint_prob 和 expected_run_length。

参考：Adams & MacKay 2007, "Bayesian Online Changepoint Detection" (arXiv 0710.3742)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

DEFAULT_HAZARD_LAMBDA = 50.0
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
DEFAULT_MAX_RUN_LENGTH = 200
DEFAULT_CHANGEPOINT_THRESHOLD = 0.30
DEFAULT_ENTROPY_WINDOW = 50
KENO_NUMBER_COUNT = 80
DRAW_SIZE = 20
GAUSSIAN_PRIOR_MEAN = 0.5
GAUSSIAN_PRIOR_VAR = 0.05
GAUSSIAN_MIN_VAR = 1e-4

FeatureKind = Literal["overlap", "entropy_rolling"]
ObservationModel = Literal["beta_bernoulli", "gaussian"]


@dataclass(frozen=True)
class BOCPDConfig:
    history_path: Path
    output_dir: Path
    hazard_lambda: float = DEFAULT_HAZARD_LAMBDA
    prior_alpha: float = DEFAULT_PRIOR_ALPHA
    prior_beta: float = DEFAULT_PRIOR_BETA
    max_run_length: int = DEFAULT_MAX_RUN_LENGTH
    changepoint_threshold: float = DEFAULT_CHANGEPOINT_THRESHOLD
    feature: FeatureKind = "overlap"
    observation_model: ObservationModel = "beta_bernoulli"
    entropy_window: int = DEFAULT_ENTROPY_WINDOW


@dataclass(frozen=True)
class BOCPDResult:
    periods: list[str]
    observed: list[float]
    changepoint_prob: list[float]
    expected_run_length: list[float]
    detected_changepoints: list[dict[str, Any]]

    def as_per_period(self) -> list[dict[str, Any]]:
        return [
            {
                "period": period,
                "observed": round(obs, 6),
                "changepoint_prob": round(cp, 6),
                "expected_run_length": round(rl, 4),
            }
            for period, obs, cp, rl in zip(self.periods, self.observed, self.changepoint_prob, self.expected_run_length)
        ]


def overlap_rate(prev_numbers: set[int], curr_numbers: set[int], draw_size: int = 20) -> float:
    return len(prev_numbers & curr_numbers) / draw_size


def build_observed(history: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[float]]:
    rows = sorted(history, key=lambda row: int(row["period"]))
    periods: list[str] = []
    observed: list[float] = []
    prev: set[int] | None = None
    for row in rows:
        nums = set(int(n) for n in row.get("numbers") or [])
        if prev is not None:
            periods.append(str(row["period"]))
            observed.append(overlap_rate(prev, nums))
        prev = nums
    return periods, observed


def build_observed_entropy(
    history: Sequence[Mapping[str, Any]],
    window: int = DEFAULT_ENTROPY_WINDOW,
) -> tuple[list[str], list[float]]:
    """Rolling-window number-frequency entropy.

    For each period P (with index >= window), look at numbers drawn in the past
    ``window`` periods, count per-number frequency, normalise to a distribution,
    return Shannon entropy normalised by log(80) so value ∈ [0, 1].
    High = uniform = stable; low = some numbers dominating = potential regime shift.
    """
    rows = sorted(history, key=lambda row: int(row["period"]))
    draws = [set(int(n) for n in row.get("numbers") or []) for row in rows]
    periods_all = [str(row["period"]) for row in rows]
    if len(rows) <= window:
        return [], []
    max_entropy = math.log(KENO_NUMBER_COUNT)
    periods: list[str] = []
    observed: list[float] = []
    for index in range(window, len(rows)):
        counts = np.zeros(KENO_NUMBER_COUNT, dtype=np.float64)
        for draw in draws[index - window : index]:
            for num in draw:
                if 1 <= num <= KENO_NUMBER_COUNT:
                    counts[num - 1] += 1.0
        total = counts.sum()
        if total <= 0:
            continue
        probs = counts / total
        probs = probs[probs > 0]
        entropy = float(-(probs * np.log(probs)).sum())
        periods.append(periods_all[index])
        observed.append(entropy / max_entropy)
    return periods, observed


def run_bocpd(observed: Sequence[float], config: BOCPDConfig) -> tuple[list[float], list[float]]:
    if config.observation_model == "gaussian":
        return run_bocpd_gaussian(observed, config)
    return run_bocpd_beta_bernoulli(observed, config)


def run_bocpd_beta_bernoulli(observed: Sequence[float], config: BOCPDConfig) -> tuple[list[float], list[float]]:
    n = len(observed)
    max_t = config.max_run_length
    hazard = 1.0 / config.hazard_lambda
    alpha = np.full(max_t + 1, config.prior_alpha, dtype=np.float64)
    beta = np.full(max_t + 1, config.prior_beta, dtype=np.float64)
    R = np.zeros(max_t + 1, dtype=np.float64)
    R[0] = 1.0
    changepoint_probs: list[float] = []
    expected_run_lengths: list[float] = []
    for x in observed:
        x_clipped = max(min(float(x), 1.0), 0.0)
        pred_probs = _beta_bernoulli_pdf(alpha, beta, x_clipped)
        growth = R * pred_probs * (1.0 - hazard)
        cp_mass = float((R * pred_probs * hazard).sum())
        R_new = np.zeros_like(R)
        R_new[0] = cp_mass
        upper = min(max_t, len(growth) - 1)
        R_new[1 : upper + 1] = growth[:upper]
        total = R_new.sum()
        if total > 0:
            R_new /= total
        R = R_new
        new_alpha = np.full_like(alpha, config.prior_alpha)
        new_beta = np.full_like(beta, config.prior_beta)
        new_alpha[1:] = alpha[:-1] + x_clipped
        new_beta[1:] = beta[:-1] + (1.0 - x_clipped)
        alpha = new_alpha
        beta = new_beta
        changepoint_probs.append(float(R[0]))
        run_lengths = np.arange(max_t + 1, dtype=np.float64)
        expected_run_lengths.append(float((R * run_lengths).sum()))
    return changepoint_probs, expected_run_lengths


def _beta_bernoulli_pdf(alpha: np.ndarray, beta: np.ndarray, x: float) -> np.ndarray:
    mean = alpha / (alpha + beta)
    return mean * x + (1.0 - mean) * (1.0 - x)


def run_bocpd_gaussian(observed: Sequence[float], config: BOCPDConfig) -> tuple[list[float], list[float]]:
    """Gaussian observation likelihood with running sufficient statistics per run length.

    For each run length r maintain (count, sum_x, sum_x²). Posterior mean/var
    is shrunk toward a weak prior N(GAUSSIAN_PRIOR_MEAN, GAUSSIAN_PRIOR_VAR) so
    new run lengths don't divide by zero variance.
    """
    max_t = config.max_run_length
    hazard = 1.0 / config.hazard_lambda
    counts = np.zeros(max_t + 1, dtype=np.float64)
    sum_x = np.zeros(max_t + 1, dtype=np.float64)
    sum_x2 = np.zeros(max_t + 1, dtype=np.float64)
    R = np.zeros(max_t + 1, dtype=np.float64)
    R[0] = 1.0
    changepoint_probs: list[float] = []
    expected_run_lengths: list[float] = []
    for x in observed:
        x = float(x)
        prior_weight = 1.0 / max(GAUSSIAN_PRIOR_VAR, GAUSSIAN_MIN_VAR)
        means_emp = np.where(counts > 0, sum_x / np.maximum(counts, 1.0), GAUSSIAN_PRIOR_MEAN)
        var_emp = np.where(counts > 1, sum_x2 / np.maximum(counts, 1.0) - means_emp ** 2, GAUSSIAN_PRIOR_VAR)
        var_emp = np.maximum(var_emp, GAUSSIAN_MIN_VAR)
        # Bayesian shrinkage toward prior
        post_weight = counts + prior_weight * GAUSSIAN_PRIOR_VAR
        post_mean = (sum_x + prior_weight * GAUSSIAN_PRIOR_MEAN * GAUSSIAN_PRIOR_VAR) / np.maximum(post_weight, 1e-12)
        post_var = (counts * var_emp + prior_weight * GAUSSIAN_PRIOR_VAR * GAUSSIAN_PRIOR_VAR) / np.maximum(post_weight, 1e-12)
        post_var = np.maximum(post_var, GAUSSIAN_MIN_VAR)
        pred_probs = _gaussian_pdf(x, post_mean, post_var)
        growth = R * pred_probs * (1.0 - hazard)
        cp_mass = float((R * pred_probs * hazard).sum())
        R_new = np.zeros_like(R)
        R_new[0] = cp_mass
        upper = min(max_t, len(growth) - 1)
        R_new[1 : upper + 1] = growth[:upper]
        total = R_new.sum()
        if total > 0:
            R_new /= total
        R = R_new
        new_counts = np.full_like(counts, 0.0)
        new_sum_x = np.full_like(sum_x, 0.0)
        new_sum_x2 = np.full_like(sum_x2, 0.0)
        new_counts[1:] = counts[:-1] + 1.0
        new_sum_x[1:] = sum_x[:-1] + x
        new_sum_x2[1:] = sum_x2[:-1] + x * x
        counts, sum_x, sum_x2 = new_counts, new_sum_x, new_sum_x2
        changepoint_probs.append(float(R[0]))
        run_lengths = np.arange(max_t + 1, dtype=np.float64)
        expected_run_lengths.append(float((R * run_lengths).sum()))
    return changepoint_probs, expected_run_lengths


def _gaussian_pdf(x: float, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2.0 * np.pi * var)


def detect_changepoints(periods: Sequence[str], cp_probs: Sequence[float], threshold: float) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for period, prob in zip(periods, cp_probs):
        if prob >= threshold:
            events.append({"period": period, "changepoint_prob": round(prob, 6)})
    return events


def run(config: BOCPDConfig) -> dict[str, Any]:
    history = json.loads(config.history_path.read_text(encoding="utf-8"))
    if config.feature == "entropy_rolling":
        periods, observed = build_observed_entropy(history, window=config.entropy_window)
    else:
        periods, observed = build_observed(history)
    cp_probs, rl_expected = run_bocpd(observed, config)
    result = BOCPDResult(
        periods=periods,
        observed=observed,
        changepoint_prob=cp_probs,
        expected_run_length=rl_expected,
        detected_changepoints=detect_changepoints(periods, cp_probs, config.changepoint_threshold),
    )
    payload = {
        "stage": "stage48_bocpd_regime_gate",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": _config_payload(config),
        "summary": _summary(result, config),
        "detected_changepoints": result.detected_changepoints,
    }
    _write_outputs(payload, result, config.output_dir)
    return payload


def _config_payload(config: BOCPDConfig) -> dict[str, Any]:
    return {
        "hazard_lambda": config.hazard_lambda,
        "prior_alpha": config.prior_alpha,
        "prior_beta": config.prior_beta,
        "max_run_length": config.max_run_length,
        "changepoint_threshold": config.changepoint_threshold,
        "feature": config.feature,
        "observation_model": config.observation_model,
        "entropy_window": config.entropy_window,
        "draw_size": DRAW_SIZE,
    }


def _summary(result: BOCPDResult, config: BOCPDConfig) -> dict[str, Any]:
    cp_arr = np.array(result.changepoint_prob)
    rl_arr = np.array(result.expected_run_length)
    obs_arr = np.array(result.observed)
    last_n = 60
    tail = slice(-last_n, None)
    return {
        "total_periods": len(result.periods),
        "mean_observed_overlap": round(float(obs_arr.mean()), 6),
        "mean_changepoint_prob": round(float(cp_arr.mean()), 6),
        "max_changepoint_prob": round(float(cp_arr.max()), 6),
        "mean_expected_run_length": round(float(rl_arr.mean()), 4),
        "last60_mean_changepoint_prob": round(float(cp_arr[tail].mean()), 6),
        "last60_max_changepoint_prob": round(float(cp_arr[tail].max()), 6),
        "last60_mean_expected_run_length": round(float(rl_arr[tail].mean()), 4),
        "current_changepoint_prob": round(float(cp_arr[-1]), 6),
        "current_expected_run_length": round(float(rl_arr[-1]), 4),
        "current_regime_warning": float(cp_arr[-1]) >= config.changepoint_threshold,
        "detected_changepoint_count": len(result.detected_changepoints),
    }


def _write_outputs(payload: Mapping[str, Any], result: BOCPDResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage48_bocpd_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage48_bocpd_per_period.json").write_text(
        json.dumps(result.as_per_period(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage48_bocpd_summary.md").write_text(_markdown_summary(payload), encoding="utf-8")


def _markdown_summary(payload: Mapping[str, Any]) -> str:
    s = payload["summary"]
    cfg = payload["config"]
    lines = [
        "# Stage48 BOCPD Regime Gate · 报告",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- 数据范围: 共 {s['total_periods']} 期（基于相邻两期开奖号 overlap 率）",
        "",
        "## 配置",
        f"- hazard_lambda (期望 run length): {cfg['hazard_lambda']}",
        f"- prior Beta(α, β): ({cfg['prior_alpha']}, {cfg['prior_beta']})",
        f"- max_run_length: {cfg['max_run_length']}",
        f"- changepoint_threshold: {cfg['changepoint_threshold']}",
        "",
        "## 全期统计",
        f"- 平均相邻 overlap 率: {s['mean_observed_overlap']:.4f}（keno8 理论期望 20×19/80 ≈ 0.2375）",
        f"- 平均 changepoint 概率: {s['mean_changepoint_prob']:.4f}",
        f"- 最高 changepoint 概率: {s['max_changepoint_prob']:.4f}",
        f"- 平均 expected run length: {s['mean_expected_run_length']:.2f}",
        f"- 触发 changepoint (≥{cfg['changepoint_threshold']}) 的期数: {s['detected_changepoint_count']}",
        "",
        "## 最近 60 期",
        f"- 平均 changepoint 概率: {s['last60_mean_changepoint_prob']:.4f}",
        f"- 最高 changepoint 概率: {s['last60_max_changepoint_prob']:.4f}",
        f"- 平均 expected run length: {s['last60_mean_expected_run_length']:.2f}",
        "",
        "## 当前期",
        f"- changepoint 概率: {s['current_changepoint_prob']:.4f}",
        f"- expected run length: {s['current_expected_run_length']:.2f}",
        f"- regime 切换预警: {'是 ⚠' if s['current_regime_warning'] else '否'}",
        "",
        "## 解读",
        "- changepoint 概率高（接近 1）= 模型认为下一期 regime 可能切换；",
        "  低（接近 0）= 当前 regime 持续",
        "- expected run length = 当前 regime 已持续的加权期数",
        "- **当前为 shadow 实验，不参与 daily decision**，仅作监控信号",
    ]
    return "\n".join(lines).rstrip() + "\n"
