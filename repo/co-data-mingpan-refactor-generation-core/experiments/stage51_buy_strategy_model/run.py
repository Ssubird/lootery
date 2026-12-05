"""Stage51 buy-strategy model — per-number supervised learning.

Goal:
  Train a binary classifier P(number_i ∈ actual | history features) and use it
  to recommend, for each Keno8 play (xuan1..xuan8), the top-K numbers to bet.
  Unlike Stage50 (heuristic source sweep) the recommended numbers come from a
  trained model — there is no "always pick fusion's top-3" baseline.

Why this matters:
  User explicitly asked: 不一定按前三个号码选 ("don't just pick the first three").
  Stage50's xuan3 baseline always took ``raw_top3``. Stage51 learns the per-number
  likelihood from history, so it can pick e.g. xuan3 = [12, 47, 71] even if the
  fusion line's first three are [65, 43, 5].

Walk-forward design (no lookahead):
  - history is sorted ascending by period
  - warmup_periods = 60 (need enough to compute trailing features)
  - refit every 20 periods
  - per period P: build features from history < P, label = number ∈ actual_P
  - for each play, score 80 numbers → take top-K → evaluate with PAYOUT_TABLES

Output:
  - stage51_buy_strategy_model_report.json
      - per_play_metrics: {xuan1..xuan8} with hit/ROI/Wilson LB over windows
  - stage51_forward_recommendation.json
      - per_play.next_period_topk: K numbers recommended for the next unsettled
        period (built from features computed up to history.last)
"""

from __future__ import annotations

import json
import logging
import math
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES  # noqa: E402

PLAY_NAMES = ("xuan1", "xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8")
NUMBER_UNIVERSE = list(range(1, 81))
BASE_STAKE = 2.0

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Stage51Config:
    history_path: Path
    daily_report_path: Path
    output_dir: Path
    warmup_periods: int = 60
    refit_every: int = 20
    classifier_seed: int = 42
    last_windows: tuple[int, ...] = (60, 120, 240)
    plays: tuple[str, ...] = PLAY_NAMES


def run(config: Stage51Config) -> dict[str, Any]:
    started = time.time()
    history = _load_history(config.history_path)
    if len(history) < config.warmup_periods + 10:
        raise ValueError(
            f"history too short ({len(history)}) for warmup={config.warmup_periods}"
        )

    decisions, classifier, training_rows = _walk_forward(history, config)
    forward = _forward_recommendation(
        history=history,
        daily_report_path=config.daily_report_path,
        classifier=classifier,
        plays=config.plays,
    )
    metrics = _per_play_metrics(decisions, history, config)

    payload = {
        "stage": "stage51_buy_strategy_model",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "history_path": str(config.history_path),
            "warmup_periods": config.warmup_periods,
            "refit_every": config.refit_every,
            "last_windows": list(config.last_windows),
            "plays": list(config.plays),
        },
        "training": {
            "rows_total": training_rows,
            "feature_count": len(_FEATURE_NAMES),
            "feature_names": list(_FEATURE_NAMES),
            "seconds": round(time.time() - started, 3),
        },
        "per_play_metrics": metrics,
        "forward_recommendation": forward,
    }
    _write_outputs(payload, decisions, forward, config.output_dir)
    log.info(
        "Stage51 done: %d periods evaluated, %d training rows, %.1fs",
        len(decisions),
        training_rows,
        payload["training"]["seconds"],
    )
    return payload


# ---------- history loader ----------

def _load_history(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        {"period": str(item["period"]), "numbers": sorted(int(n) for n in item["numbers"])}
        for item in raw
    ]
    return sorted(rows, key=lambda row: int(row["period"]))


# ---------- features ----------

_FEATURE_NAMES: tuple[str, ...] = (
    "freq_last60",
    "freq_last120",
    "freq_last240",
    "gap_since_last_appearance",
    "rolling_5_appearance_count",
    "rolling_10_appearance_count",
    "rolling_20_appearance_count",
    "pair_partner_freq",
    "zone_recent_intensity",
    "parity_run_length",
    "tail_digit_recent_count",
    "neighbour_recent_count",
    "decade_appearance_count",
    "consecutive_with_top10",
    "number_value_normalized",
)


def _build_number_features(history: Sequence[Mapping[str, Any]], index: int) -> np.ndarray:
    """Build 80 × F feature matrix for the period at ``history[index]``.

    Uses only history[:index] (no lookahead). The label for this period is
    whether each number appears in history[index]['numbers'].
    """
    past = history[:index]
    if not past:
        return np.zeros((80, len(_FEATURE_NAMES)), dtype=np.float32)

    last_appearance = [-1] * 81  # index 1..80
    pair_co: dict[int, int] = {}
    decade_count = [0] * 9
    tail_count = [0] * 10
    last20 = past[-20:]
    last20_numbers = [n for row in last20 for n in row["numbers"]]

    for idx, row in enumerate(past):
        numbers = row["numbers"]
        for num in numbers:
            last_appearance[num] = idx
            tail = num % 10
            tail_count[tail] += 1 if idx >= len(past) - 20 else 0
            decade = (num - 1) // 10
            decade_count[decade] += 1 if idx >= len(past) - 60 else 0

    last5_set = set(n for row in past[-5:] for n in row["numbers"])
    last10_set = set(n for row in past[-10:] for n in row["numbers"])
    last20_set = set(n for row in past[-20:] for n in row["numbers"])
    last60_count = _count_in_window(past, 60)
    last120_count = _count_in_window(past, 120)
    last240_count = _count_in_window(past, 240)

    top10_recent = _frequency_topk(past, lookback=60, k=10)
    top10_set = set(top10_recent)
    pair_partner_freq = _pair_partner_freq(past, top10_set, lookback=120)

    features = np.zeros((80, len(_FEATURE_NAMES)), dtype=np.float32)
    for ni, num in enumerate(NUMBER_UNIVERSE):
        gap = (len(past) - 1 - last_appearance[num]) if last_appearance[num] >= 0 else len(past)
        zone = (num - 1) // 10
        tail = num % 10
        parity_run = _parity_run(past, num, lookback=10)
        consecutive = sum(1 for delta in (-1, 1) if (num + delta) in top10_set)
        features[ni] = [
            last60_count.get(num, 0) / 60.0,
            last120_count.get(num, 0) / 120.0,
            last240_count.get(num, 0) / 240.0,
            float(gap),
            float(1 if num in last5_set else 0) + 0.5 * sum(1 for r in past[-5:] if num in r["numbers"]),
            float(sum(1 for r in past[-10:] if num in r["numbers"])),
            float(sum(1 for r in past[-20:] if num in r["numbers"])),
            float(pair_partner_freq.get(num, 0)) / 120.0,
            float(decade_count[zone]) / max(1, 60),
            float(parity_run),
            float(tail_count[tail]),
            float(sum(1 for delta in (-1, 1) if 1 <= num + delta <= 80 and (num + delta) in last20_set)),
            float(decade_count[zone]),
            float(consecutive),
            (num - 1) / 79.0,
        ]
    return features


def _count_in_window(past: Sequence[Mapping[str, Any]], window: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for row in past[-window:]:
        for num in row["numbers"]:
            out[num] = out.get(num, 0) + 1
    return out


def _frequency_topk(past: Sequence[Mapping[str, Any]], lookback: int, k: int) -> list[int]:
    counter = _count_in_window(past, lookback)
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return [num for num, _ in ranked[:k]]


def _pair_partner_freq(past: Sequence[Mapping[str, Any]], top_set: set[int], lookback: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for row in past[-lookback:]:
        numbers = set(row["numbers"])
        partner_in = numbers & top_set
        for num in numbers:
            if num in top_set:
                continue
            out[num] = out.get(num, 0) + len(partner_in)
    return out


def _parity_run(past: Sequence[Mapping[str, Any]], num: int, lookback: int) -> int:
    streak = 0
    for row in past[-lookback:][::-1]:
        if num in row["numbers"]:
            streak += 1
        else:
            break
    return streak


# ---------- training / walk-forward ----------

@dataclass(frozen=True)
class PeriodDecision:
    period: str
    actual: tuple[int, ...]
    proba: tuple[float, ...]  # length 80


def _walk_forward(
    history: Sequence[Mapping[str, Any]],
    config: Stage51Config,
) -> tuple[list[PeriodDecision], Any, int]:
    classifier: Any | None = None
    decisions: list[PeriodDecision] = []
    training_xs: list[np.ndarray] = []
    training_ys: list[np.ndarray] = []
    last_fit_idx = -1
    for idx, row in enumerate(history):
        if idx < config.warmup_periods:
            features = _build_number_features(history, idx)
            label = np.asarray([1 if n in row["numbers"] else 0 for n in NUMBER_UNIVERSE], dtype=np.int32)
            training_xs.append(features)
            training_ys.append(label)
            continue
        if classifier is None or (idx - last_fit_idx) >= config.refit_every:
            classifier = _fit_classifier(training_xs, training_ys, config)
            last_fit_idx = idx
        features = _build_number_features(history, idx)
        proba = classifier.predict_proba(features)[:, 1]
        decisions.append(
            PeriodDecision(
                period=row["period"],
                actual=tuple(row["numbers"]),
                proba=tuple(float(p) for p in proba),
            )
        )
        label = np.asarray([1 if n in row["numbers"] else 0 for n in NUMBER_UNIVERSE], dtype=np.int32)
        training_xs.append(features)
        training_ys.append(label)
    if not training_xs:
        raise RuntimeError("walk-forward produced no training data")
    classifier = _fit_classifier(training_xs, training_ys, config)
    return decisions, classifier, sum(len(y) for y in training_ys)


def _fit_classifier(
    xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], config: Stage51Config
) -> Any:
    x = np.vstack(xs)
    y = np.concatenate(ys)
    classifier = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.05, max_depth=4, random_state=config.classifier_seed
    )
    classifier.fit(x, y)
    return classifier


# ---------- evaluation per play ----------

def _per_play_metrics(
    decisions: Sequence[PeriodDecision], history: Sequence[Mapping[str, Any]], config: Stage51Config
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for play in config.plays:
        k = int(play.replace("xuan", ""))
        payout = PAYOUT_TABLES[play]
        per_period_rows: list[dict[str, Any]] = []
        for decision in decisions:
            top_k = _topk(decision.proba, k)
            actual_set = set(decision.actual)
            hits = len(set(top_k) & actual_set)
            stake = BASE_STAKE
            gross = float(payout.get(hits, 0.0))
            per_period_rows.append({
                "period": decision.period,
                "tickets": top_k,
                "actual_hits": hits,
                "stake": stake,
                "gross": gross,
                "net": gross - stake,
            })
        out[play] = {
            "k": k,
            "period_count": len(per_period_rows),
            "windows": {
                f"last{window}": _summarize(per_period_rows[-window:])
                for window in config.last_windows
            },
            "expected_value_per_period": _expected_value(payout, k),
        }
    return out


def _topk(proba: Sequence[float], k: int) -> list[int]:
    enumerated = sorted(enumerate(proba), key=lambda kv: -kv[1])
    return sorted([NUMBER_UNIVERSE[idx] for idx, _ in enumerated[:k]])


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"period_count": 0, "hit_count": 0, "hit_rate": 0.0, "stake": 0.0, "gross": 0.0, "net": 0.0, "roi": 0.0}
    stake = sum(float(r["stake"]) for r in rows)
    gross = sum(float(r["gross"]) for r in rows)
    hits = sum(1 for r in rows if r["gross"] > 0)
    return {
        "period_count": len(rows),
        "hit_count": hits,
        "hit_rate": round(hits / len(rows), 6),
        "stake": round(stake, 2),
        "gross": round(gross, 2),
        "net": round(gross - stake, 2),
        "roi": round((gross - stake) / stake, 6) if stake else 0.0,
        "block5_wilson_lb": _block5_lb(rows),
    }


def _block5_lb(rows: Sequence[Mapping[str, Any]]) -> float:
    blocks = len(rows) // 5
    if blocks <= 0:
        return 0.0
    successes = sum(
        1
        for idx in range(blocks)
        if any(r["gross"] > 0 for r in rows[5 * idx : 5 * idx + 5])
    )
    p = successes / blocks
    z = 1.959963984540054
    denom = 1.0 + z * z / blocks
    centre = (p + z * z / (2 * blocks)) / denom
    half = (z / denom) * ((p * (1 - p) / blocks + z * z / (4 * blocks * blocks)) ** 0.5)
    return round(max(0.0, centre - half), 6)


def _expected_value(payout: Mapping[int, float], k: int) -> float:
    """Random-baseline EV for choosing k numbers in Keno8 (80 numbers, 20 drawn)."""
    expected = 0.0
    for hits, prize in payout.items():
        prob = _hypergeom_pmf(80, 20, k, hits)
        expected += float(prize) * float(prob)
    return round(expected, 6)


def _hypergeom_pmf(N: int, K: int, n: int, k: int) -> float:
    if k > min(n, K) or k < max(0, n - (N - K)):
        return 0.0
    return math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n)


# ---------- forward recommendation ----------

def _forward_recommendation(
    *,
    history: Sequence[Mapping[str, Any]],
    daily_report_path: Path,
    classifier: Any,
    plays: Sequence[str],
) -> dict[str, Any]:
    features = _build_number_features(history, index=len(history))  # all of history available
    proba = classifier.predict_proba(features)[:, 1]
    rankings = sorted(enumerate(proba), key=lambda kv: -kv[1])
    ranked_numbers = [NUMBER_UNIVERSE[idx] for idx, _ in rankings]
    ranked_scores = [float(score) for _, score in rankings]

    daily = json.loads(daily_report_path.read_text(encoding="utf-8")) if daily_report_path.exists() else {}
    target_period = str((daily.get("target") or {}).get("period") or "")

    per_play: dict[str, Any] = {}
    for play in plays:
        k = int(play.replace("xuan", ""))
        per_play[play] = {
            "k": k,
            "top_k_numbers": ranked_numbers[:k],
            "top_k_scores": ranked_scores[:k],
            "expected_value_per_stake": _expected_value(PAYOUT_TABLES[play], k),
        }
    return {
        "target_period": target_period,
        "ranked_numbers_top20": ranked_numbers[:20],
        "ranked_scores_top20": [round(s, 4) for s in ranked_scores[:20]],
        "per_play": per_play,
    }


# ---------- output ----------

def _write_outputs(
    payload: Mapping[str, Any],
    decisions: Sequence[PeriodDecision],
    forward: Mapping[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage51_buy_strategy_model_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "stage51_forward_recommendation.json").write_text(
        json.dumps(forward, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    per_period = [
        {
            "period": d.period,
            "top10_indices": _topk(d.proba, 10),
            "actual_hits_top5": len(set(_topk(d.proba, 5)) & set(d.actual)),
            "actual_hits_top10": len(set(_topk(d.proba, 10)) & set(d.actual)),
        }
        for d in decisions[-30:]
    ]
    (output_dir / "stage51_recent_30_periods.json").write_text(
        json.dumps(per_period, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "stage51_summary.md").write_text(_markdown(payload, forward), encoding="utf-8")


def _markdown(payload: Mapping[str, Any], forward: Mapping[str, Any]) -> str:
    lines = [
        "# Stage51 Buy-Strategy Model",
        "",
        f"generated_at: `{payload['generated_at']}`",
        f"training_rows: `{payload['training']['rows_total']}` · "
        f"feature_count: `{payload['training']['feature_count']}` · "
        f"training_seconds: `{payload['training']['seconds']}`",
        "",
        f"## Forward recommendation · target_period = `{forward.get('target_period') or 'n/a'}`",
        "",
        "| 玩法 | K | 推荐号码 | 期望/单注 |",
        "|---|---|---|---|",
    ]
    for play, row in (forward.get("per_play") or {}).items():
        nums = ", ".join(f"{n:02d}" for n in row["top_k_numbers"])
        lines.append(f"| {play} | {row['k']} | {nums} | {row['expected_value_per_stake']} |")
    lines += ["", "## OOS metrics (per play, last240 window)", "", "| 玩法 | hit_rate | ROI | block5 Wilson LB |", "|---|---|---|---|"]
    for play, metrics in (payload.get("per_play_metrics") or {}).items():
        win = (metrics.get("windows") or {}).get("last240") or {}
        lines.append(
            f"| {play} | {win.get('hit_rate', 0):.3f} | {win.get('roi', 0):.3f} | {win.get('block5_wilson_lb', 0):.3f} |"
        )
    return "\n".join(lines).rstrip() + "\n"
