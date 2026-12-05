"""Stage87 - full 80-number shadow ranker window sweep.

This experiment tests whether number-level ranking can be learned from the
complete 1..80 universe without replacing the promoted ticket verifier.
All features for period T are built only from draws before T.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

NUMBER_MIN = 1
NUMBER_MAX = 80
DRAW_SIZE = 20
NUMBERS = np.arange(NUMBER_MIN, NUMBER_MAX + 1, dtype=np.int16)
DEFAULT_WINDOWS = (12, 20, 30, 40, 60, 100, 180, 240, 480)
DEFAULT_CUTS = (5, 10, 12, 20, 30, 40)
DEFAULT_EVAL_PERIODS = 240
DEFAULT_TRAIN_LOOKBACK = 720
DEFAULT_REFIT_EVERY = 20
GAP_CAP = 80.0
BOOTSTRAP_N = 3000

DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v121_stage87_full80_shadow_ranker_20260531"


@dataclass(frozen=True)
class Draw:
    period: str
    date: str | None
    numbers: frozenset[int]


@dataclass(frozen=True)
class Stage87Config:
    history_path: Path
    predict_path: Path
    output_dir: Path
    windows: tuple[int, ...]
    cuts: tuple[int, ...]
    eval_periods: int
    train_lookback: int
    refit_every: int


@dataclass(frozen=True)
class FeatureStore:
    matrix: np.ndarray
    cube: np.ndarray
    names: tuple[str, ...]
    static_cols: tuple[int, ...]
    window_cols: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class ExperimentContext:
    config: Stage87Config
    draws: tuple[Draw, ...]
    store: FeatureStore


def run(config: Stage87Config) -> dict[str, Any]:
    draws = tuple(load_history(config.history_path))
    matrix = draw_matrix(draws)
    store = build_feature_store(matrix, config.windows)
    ctx = ExperimentContext(config=config, draws=draws, store=store)
    eval_indices = evaluation_indices(ctx)
    scores = evaluate_models(ctx, eval_indices)
    tops = top_models(scores, primary_cut=12)
    payload = {
        "stage": "stage87_full80_shadow_ranker",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "complete_80_number_pool_can_be_used_as_shadow_ranking_if_oos_ranking_is_better_than_window_baselines",
        "config": config_payload(config),
        "data_scope": data_scope(draws, eval_indices),
        "feature_names": list(store.names),
        "model_count": len(scores),
        "ranking_summary": ranking_summary(scores, config.cuts),
        "top_models": tops,
        "bootstrap_vs_freq30": bootstrap_panel(scores, baseline="freq_hot_w30", cut=12),
        "forward_shadow": forward_shadow(ctx, tuple(item["name"] for item in tops[:8])),
        "verdict": verdict(scores),
    }
    write_outputs(payload, config.output_dir)
    return payload


def load_history(path: Path) -> list[Draw]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"history must be list: {path}")
    rows = []
    for item in raw:
        numbers = item.get("numbers") or []
        if len(numbers) != DRAW_SIZE:
            continue
        rows.append(Draw(str(item["period"]), item.get("timestamp") or item.get("date"), frozenset(map(int, numbers))))
    return sorted(rows, key=lambda row: int(row.period))


def draw_matrix(draws: Sequence[Draw]) -> np.ndarray:
    matrix = np.zeros((len(draws), NUMBER_MAX), dtype=np.int8)
    for row_index, draw in enumerate(draws):
        for number in draw.numbers:
            if NUMBER_MIN <= number <= NUMBER_MAX:
                matrix[row_index, number - 1] = 1
    return matrix


def build_feature_store(matrix: np.ndarray, windows: Sequence[int]) -> FeatureStore:
    names, columns = feature_names(windows)
    cube = np.zeros((matrix.shape[0], NUMBER_MAX, len(names)), dtype=np.float32)
    cumulative = np.vstack([np.zeros((1, NUMBER_MAX), dtype=np.int32), np.cumsum(matrix, axis=0)])
    gaps = gap_matrix(matrix)
    for index in range(matrix.shape[0]):
        cube[index] = feature_frame(cumulative, matrix, gaps, windows, index)
    return FeatureStore(matrix=matrix, cube=cube, names=names, static_cols=columns["static"], window_cols=columns["window"])


def feature_names(windows: Sequence[int]) -> tuple[tuple[str, ...], dict[str, Any]]:
    names = ["number_norm", "zone_norm", "tail_norm", "parity", "gap_norm", "prev_hit"]
    static_cols = tuple(range(len(names)))
    window_cols: dict[int, tuple[int, ...]] = {}
    for window in windows:
        start = len(names)
        names.extend([
            f"freq_w{window}",
            f"dev_w{window}",
            f"zone_rate_w{window}",
            f"tail_rate_w{window}",
            f"parity_rate_w{window}",
            f"freq_minus_zone_w{window}",
        ])
        window_cols[int(window)] = tuple(range(start, len(names)))
    return tuple(names), {"static": static_cols, "window": window_cols}


def gap_matrix(matrix: np.ndarray) -> np.ndarray:
    last_seen = np.full(NUMBER_MAX, -1, dtype=np.int32)
    gaps = np.full(matrix.shape, GAP_CAP, dtype=np.float32)
    for index in range(matrix.shape[0]):
        seen = last_seen >= 0
        gaps[index, seen] = np.minimum(index - last_seen[seen], GAP_CAP)
        hit_numbers = np.flatnonzero(matrix[index] == 1)
        last_seen[hit_numbers] = index
    return gaps


def feature_frame(
    cumulative: np.ndarray,
    matrix: np.ndarray,
    gaps: np.ndarray,
    windows: Sequence[int],
    index: int,
) -> np.ndarray:
    numbers = NUMBERS.astype(np.float32)
    zone = ((NUMBERS - 1) // 10).astype(np.float32)
    tail = (NUMBERS % 10).astype(np.float32)
    parity = (NUMBERS % 2).astype(np.float32)
    cols = [
        numbers / float(NUMBER_MAX),
        zone / 7.0,
        tail / 9.0,
        parity,
        gaps[index] / GAP_CAP,
        matrix[index - 1].astype(np.float32) if index > 0 else np.zeros(NUMBER_MAX, dtype=np.float32),
    ]
    for window in windows:
        cols.extend(window_feature_columns(cumulative, index, int(window)))
    return np.stack(cols, axis=1)


def window_feature_columns(cumulative: np.ndarray, index: int, window: int) -> list[np.ndarray]:
    start = max(0, index - window)
    denom = max(index - start, 1)
    counts = (cumulative[index] - cumulative[start]).astype(np.float32)
    freq = counts / float(denom)
    zone_rate = grouped_rate(counts, group_size=10, denominator=denom)
    tail_rate = tail_rate_column(counts, denom)
    parity_rate = parity_rate_column(counts, denom)
    return [freq, freq - 0.25, zone_rate, tail_rate, parity_rate, freq - zone_rate]


def grouped_rate(counts: np.ndarray, *, group_size: int, denominator: int) -> np.ndarray:
    out = np.zeros(NUMBER_MAX, dtype=np.float32)
    for start in range(0, NUMBER_MAX, group_size):
        end = start + group_size
        out[start:end] = counts[start:end].sum() / float(denominator * group_size)
    return out


def tail_rate_column(counts: np.ndarray, denominator: int) -> np.ndarray:
    out = np.zeros(NUMBER_MAX, dtype=np.float32)
    for tail in range(10):
        indices = np.arange(tail - 1 if tail else 9, NUMBER_MAX, 10)
        out[indices] = counts[indices].sum() / float(denominator * len(indices))
    return out


def parity_rate_column(counts: np.ndarray, denominator: int) -> np.ndarray:
    out = np.zeros(NUMBER_MAX, dtype=np.float32)
    for parity in (0, 1):
        indices = np.flatnonzero(NUMBERS % 2 == parity)
        out[indices] = counts[indices].sum() / float(denominator * len(indices))
    return out


def evaluation_indices(ctx: ExperimentContext) -> tuple[int, ...]:
    min_index = max(max(ctx.config.windows), ctx.config.train_lookback)
    start = max(min_index, len(ctx.draws) - ctx.config.eval_periods)
    if start >= len(ctx.draws):
        raise ValueError(f"no evaluation periods: start={start}, draws={len(ctx.draws)}")
    return tuple(range(start, len(ctx.draws)))


def evaluate_models(ctx: ExperimentContext, eval_indices: Sequence[int]) -> dict[str, Any]:
    results = empty_results(ctx)
    bundle: dict[str, Any] = {}
    for offset, index in enumerate(eval_indices):
        if offset % ctx.config.refit_every == 0:
            bundle = fit_bundle(ctx, index)
        actual = set(np.flatnonzero(ctx.store.matrix[index] == 1) + 1)
        for name, scores in score_all(ctx, index, bundle).items():
            ranking = tuple(int(n) for n in NUMBERS[np.argsort(-scores)])
            update_results(results[name], ranking, scores, actual, ctx.config.cuts)
    return finalize_results(results)


def empty_results(ctx: ExperimentContext) -> dict[str, Any]:
    names = set(heuristic_names(ctx.config.windows))
    names.update(f"logit_w{window}" for window in ctx.config.windows)
    names.update({"mean_logit_windows", "fusion_logit", "fusion_hgb"})
    return {name: {"hits": {str(cut): [] for cut in ctx.config.cuts}, "auc": [], "top40": []} for name in sorted(names)}


def heuristic_names(windows: Sequence[int]) -> tuple[str, ...]:
    base = [f"freq_hot_w{window}" for window in windows]
    base.extend(f"freq_cold_w{window}" for window in windows)
    return tuple(base + ["gap_omission", "blend_short", "blend_mid", "blend_long", "blend_all"])


def fit_bundle(ctx: ExperimentContext, eval_index: int) -> dict[str, Any]:
    train_indices = tuple(range(max(0, eval_index - ctx.config.train_lookback), eval_index))
    y = ctx.store.matrix[list(train_indices)].reshape(-1)
    full_x = ctx.store.cube[list(train_indices)].reshape(-1, len(ctx.store.names))
    models: dict[str, Any] = {}
    for window in ctx.config.windows:
        cols = selected_columns(ctx, window=window)
        models[f"logit_w{window}"] = fit_logistic(full_x[:, cols], y)
    models["fusion_logit"] = fit_logistic(full_x, y)
    models["fusion_hgb"] = fit_hgb(full_x, y)
    return models


def selected_columns(ctx: ExperimentContext, *, window: int) -> tuple[int, ...]:
    return ctx.store.static_cols + ctx.store.window_cols[int(window)]


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray) -> Any:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.45, class_weight="balanced", max_iter=800, solver="lbfgs", random_state=87),
    )
    return model.fit(x_train, y_train)


def fit_hgb(x_train: np.ndarray, y_train: np.ndarray) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=80,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=0.08,
        random_state=87,
    )
    return model.fit(x_train, y_train)


def score_all(ctx: ExperimentContext, index: int, bundle: Mapping[str, Any]) -> dict[str, np.ndarray]:
    frame = ctx.store.cube[index]
    scores = heuristic_scores(ctx, frame)
    logit_scores = []
    for window in ctx.config.windows:
        name = f"logit_w{window}"
        values = bundle[name].predict_proba(frame[:, selected_columns(ctx, window=window)])[:, 1]
        scores[name] = values.astype(np.float32)
        logit_scores.append(values)
    scores["mean_logit_windows"] = np.mean(np.vstack(logit_scores), axis=0).astype(np.float32)
    scores["fusion_logit"] = bundle["fusion_logit"].predict_proba(frame)[:, 1].astype(np.float32)
    scores["fusion_hgb"] = bundle["fusion_hgb"].predict_proba(frame)[:, 1].astype(np.float32)
    return scores


def heuristic_scores(ctx: ExperimentContext, frame: np.ndarray) -> dict[str, np.ndarray]:
    scores: dict[str, np.ndarray] = {}
    gap = frame[:, ctx.store.names.index("gap_norm")]
    for window in ctx.config.windows:
        freq = frame[:, ctx.store.names.index(f"freq_w{window}")]
        scores[f"freq_hot_w{window}"] = freq
        scores[f"freq_cold_w{window}"] = -freq + 0.05 * gap
    scores["gap_omission"] = gap
    scores["blend_short"] = blend(frame, ctx, (12, 20, 30))
    scores["blend_mid"] = blend(frame, ctx, (30, 40, 60, 100))
    scores["blend_long"] = blend(frame, ctx, (100, 180, 240, 480))
    scores["blend_all"] = blend(frame, ctx, ctx.config.windows)
    return scores


def blend(frame: np.ndarray, ctx: ExperimentContext, windows: Sequence[int]) -> np.ndarray:
    valid = [window for window in windows if window in ctx.config.windows]
    cols = [ctx.store.names.index(f"freq_w{window}") for window in valid]
    if not cols:
        return np.zeros(NUMBER_MAX, dtype=np.float32)
    return np.mean(frame[:, cols], axis=1)


def update_results(
    result: dict[str, Any],
    ranking: Sequence[int],
    scores: np.ndarray,
    actual: set[int],
    cuts: Sequence[int],
) -> None:
    for cut in cuts:
        result["hits"][str(cut)].append(sum(number in actual for number in ranking[:cut]))
    labels = np.array([1 if int(number) in actual else 0 for number in NUMBERS], dtype=np.int8)
    result["auc"].append(float(roc_auc_score(labels, scores)))
    result["top40"].append(list(ranking[:40]))


def finalize_results(results: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for name, row in results.items():
        out[name] = {
            "hits": {cut: hit_summary_with_series(values) for cut, values in row["hits"].items()},
            "auc_mean": round(float(np.mean(row["auc"])), 6),
            "top40": row["top40"],
        }
    return out


def hit_summary_with_series(values: Sequence[int]) -> dict[str, Any]:
    summary = hit_summary(values)
    summary["series"] = [int(value) for value in values]
    return summary


def hit_summary(values: Sequence[int]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.int16)
    exact = {str(value): int(np.sum(arr == value)) for value in sorted(set(arr.tolist()))}
    return {
        "n": int(len(arr)),
        "avg_hits": round(float(np.mean(arr)), 6),
        "ge3": int(np.sum(arr >= 3)),
        "ge4": int(np.sum(arr >= 4)),
        "ge5": int(np.sum(arr >= 5)),
        "zero": int(np.sum(arr == 0)),
        "min": int(np.min(arr)),
        "max": int(np.max(arr)),
        "exact": exact,
    }


def ranking_summary(scores: Mapping[str, Any], cuts: Sequence[int]) -> dict[str, Any]:
    return {name: {"hits": row["hits"], "auc_mean": row["auc_mean"]} for name, row in scores.items()}


def top_models(scores: Mapping[str, Any], *, primary_cut: int) -> list[dict[str, Any]]:
    rows = []
    key = str(primary_cut)
    for name, row in scores.items():
        rows.append({
            "name": name,
            "top12_avg": float(row["hits"][key]["avg_hits"]),
            "top12_ge4": int(row["hits"][key]["ge4"]),
            "top20_avg": float(row["hits"]["20"]["avg_hits"]),
            "auc_mean": float(row["auc_mean"]),
            **random_comparison(float(row["hits"][key]["avg_hits"]), primary_cut, int(row["hits"][key]["n"]), len(scores)),
        })
    return sorted(rows, key=lambda item: (-item["top12_avg"], -item["top20_avg"], -item["auc_mean"], item["name"]))[:15]


def bootstrap_panel(scores: Mapping[str, Any], *, baseline: str, cut: int) -> list[dict[str, Any]]:
    if baseline not in scores:
        return []
    rows = []
    for item in top_models(scores, primary_cut=cut)[:10]:
        name = item["name"]
        left = score_series(scores, name, cut)
        right = score_series(scores, baseline, cut)
        boot = paired_bootstrap(left, right)
        rows.append({"model": name, "baseline": baseline, "cut": cut, **boot})
    return rows


def score_series(scores: Mapping[str, Any], name: str, cut: int) -> list[int]:
    return [int(value) for value in scores[name]["hits"][str(cut)]["series"]]


def paired_bootstrap(left: Sequence[int], right: Sequence[int]) -> dict[str, Any]:
    left_arr = np.asarray(left, dtype=np.float32)
    right_arr = np.asarray(right, dtype=np.float32)
    diff = left_arr - right_arr
    rng = np.random.default_rng(8700)
    draws = rng.integers(0, len(diff), size=(BOOTSTRAP_N, len(diff)))
    means = diff[draws].mean(axis=1)
    return {
        "mean_diff": round(float(diff.mean()), 6),
        "p_le_zero": round(float(np.mean(means <= 0.0)), 6),
        "ci95": [round(float(np.quantile(means, 0.025)), 6), round(float(np.quantile(means, 0.975)), 6)],
    }


def random_comparison(avg_hits: float, cut: int, periods: int, model_count: int) -> dict[str, Any]:
    expected = cut * DRAW_SIZE / NUMBER_MAX
    variance = cut * 0.25 * 0.75 * ((NUMBER_MAX - cut) / (NUMBER_MAX - 1))
    standard_error = math.sqrt(variance / periods)
    z_score = (avg_hits - expected) / standard_error if standard_error else 0.0
    p_one_sided = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    return {
        "top12_delta_random": round(avg_hits - expected, 6),
        "top12_z_vs_random": round(z_score, 6),
        "top12_p_vs_random": round(p_one_sided, 6),
        "top12_bonferroni_p": round(min(1.0, p_one_sided * model_count), 6),
    }


def verdict(scores: Mapping[str, Any]) -> dict[str, Any]:
    best = top_models(scores, primary_cut=12)[0]
    random_top12 = 12 * DRAW_SIZE / NUMBER_MAX
    return {
        "production_allowed": False,
        "best_shadow_model": best["name"],
        "best_top12_avg": best["top12_avg"],
        "random_top12_expected": random_top12,
        "above_random_top12": bool(best["top12_avg"] > random_top12),
        "recommendation": "shadow_only; use as Stage39 feature only if ticket-level verifier improves in a separate paired test",
    }


def forward_shadow(ctx: ExperimentContext, selected_names: Sequence[str]) -> dict[str, Any]:
    target = load_target(ctx.config.predict_path)
    final_index = len(ctx.draws)
    frame = feature_frame_for_forward(ctx, final_index)
    bundle = fit_bundle(ctx, final_index)
    rows = {}
    for name, scores in score_all_forward(ctx, frame, bundle).items():
        ranking = tuple(int(n) for n in NUMBERS[np.argsort(-scores)])
        rows[name] = list(ranking[:40])
    return {"target": target, "top_models": {name: rows[name] for name in selected_names if name in rows}}


def feature_frame_for_forward(ctx: ExperimentContext, index: int) -> np.ndarray:
    cumulative = np.vstack([np.zeros((1, NUMBER_MAX), dtype=np.int32), np.cumsum(ctx.store.matrix, axis=0)])
    forward_matrix = np.vstack([ctx.store.matrix, np.zeros((1, NUMBER_MAX), dtype=np.int8)])
    forward_gaps = gap_matrix(forward_matrix)
    return feature_frame(cumulative, forward_matrix, forward_gaps, ctx.config.windows, index)


def score_all_forward(ctx: ExperimentContext, frame: np.ndarray, bundle: Mapping[str, Any]) -> dict[str, np.ndarray]:
    scores = heuristic_scores(ctx, frame)
    logit_scores = []
    for window in ctx.config.windows:
        name = f"logit_w{window}"
        values = bundle[name].predict_proba(frame[:, selected_columns(ctx, window=window)])[:, 1]
        scores[name] = values.astype(np.float32)
        logit_scores.append(values)
    scores["mean_logit_windows"] = np.mean(np.vstack(logit_scores), axis=0).astype(np.float32)
    scores["fusion_logit"] = bundle["fusion_logit"].predict_proba(frame)[:, 1].astype(np.float32)
    scores["fusion_hgb"] = bundle["fusion_hgb"].predict_proba(frame)[:, 1].astype(np.float32)
    return scores


def load_target(path: Path) -> dict[str, Any]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    latest = rows[-1] if isinstance(rows, list) and rows else {}
    return {"period": str(latest.get("period")), "date": latest.get("date")}


def data_scope(draws: Sequence[Draw], eval_indices: Sequence[int]) -> dict[str, Any]:
    return {
        "history_count": len(draws),
        "first_period": draws[0].period,
        "last_settled_period": draws[-1].period,
        "eval_periods": len(eval_indices),
        "eval_first_period": draws[eval_indices[0]].period,
        "eval_last_period": draws[eval_indices[-1]].period,
    }


def config_payload(config: Stage87Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "windows": list(config.windows),
        "cuts": list(config.cuts),
        "eval_periods": config.eval_periods,
        "train_lookback": config.train_lookback,
        "refit_every": config.refit_every,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage87_full80_shadow_ranker_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage87_full80_shadow_ranker_summary.md").write_text(markdown(payload), encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage87 - Full80 Shadow Ranker",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{payload['data_scope']['eval_first_period']}` to `{payload['data_scope']['eval_last_period']}`",
        f"- models: `{payload['model_count']}`",
        "",
        "## Top Models",
        "",
        "| rank | model | top12 avg | delta random | bonf p | top12 ge4 | top20 avg | auc |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(payload["top_models"], start=1):
        lines.append(
            f"| {rank} | `{row['name']}` | {row['top12_avg']:.3f} | "
            f"{row['top12_delta_random']:+.3f} | {row['top12_bonferroni_p']:.4f} | "
            f"{row['top12_ge4']} | {row['top20_avg']:.3f} | {row['auc_mean']:.4f} |"
        )
    lines.extend(["", "## Verdict", "", f"- production_allowed: `{payload['verdict']['production_allowed']}`"])
    lines.append(f"- best_shadow_model: `{payload['verdict']['best_shadow_model']}`")
    lines.append(f"- best_top12_avg: `{payload['verdict']['best_top12_avg']:.3f}`")
    lines.append(f"- random_top12_expected: `{payload['verdict']['random_top12_expected']:.3f}`")
    lines.extend(["", "## Forward Shadow", ""])
    for name, ranking in payload["forward_shadow"]["top_models"].items():
        lines.append(f"- `{name}` top40: {' '.join(str(n) for n in ranking)}")
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=DEFAULT_EVAL_PERIODS)
    parser.add_argument("--train-lookback", type=int, default=DEFAULT_TRAIN_LOOKBACK)
    parser.add_argument("--refit-every", type=int, default=DEFAULT_REFIT_EVERY)
    parser.add_argument("--windows", type=int, nargs="+", default=list(DEFAULT_WINDOWS))
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage87Config:
    return Stage87Config(
        history_path=args.history,
        predict_path=args.predict,
        output_dir=args.output_dir,
        windows=tuple(int(value) for value in args.windows),
        cuts=DEFAULT_CUTS,
        eval_periods=int(args.eval_periods),
        train_lookback=int(args.train_lookback),
        refit_every=int(args.refit_every),
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps(
        {"output_dir": payload["config"].get("output_dir", str(DEFAULT_OUTPUT)), "verdict": payload["verdict"]},
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
