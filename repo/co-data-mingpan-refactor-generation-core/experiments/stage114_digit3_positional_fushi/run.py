"""Stage114 - 福彩3D / 排列三 直选定位复式 audit."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES, get_spec
from experiments.stage114_digit3_positional_fushi.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v154_stage114_digit3_positional_fushi_20260603"
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"
DIGITS = tuple(range(10))
WIDTHS = (4, 5, 5)
POSITION_NAMES = ("hundreds", "tens", "ones")
USER_FIXED_POOLS = ((0, 2, 5, 6), (1, 3, 5, 9, 7), (0, 1, 3, 6, 8))
RECENT_PERIODS = 240
LONG_PERIODS = 720
WINDOWS = ("full", "last30", "last60", "last100", "last180", "last365", "last720")
STRATEGY_WINDOWS = (30, 60, 180, 365)
PoolBuilder = Callable[[Sequence[Mapping[str, Any]], int], tuple[tuple[int, ...], ...]]


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...] = ("3d", "pl3")
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = RECENT_PERIODS
    long_periods: int = LONG_PERIODS


@dataclass(frozen=True)
class Strategy:
    name: str
    builder: PoolBuilder


@dataclass(frozen=True)
class StrategyEval:
    rows: Sequence[Mapping[str, Any]]
    targets: Sequence[Mapping[str, Any]]
    strategy: Strategy
    label: str


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_history(lottery)
    recent = rows[-config.recent_periods :]
    long = rows[-config.long_periods :]
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "user_fixed_windows": user_fixed_windows(rows),
        "recent_top": strategy_comparison(rows, recent, config, label="recent"),
        "long_top": strategy_comparison(rows, long, config, label="long"),
        "forward": forward_pools(rows),
    }


def load_history(lottery: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{lottery}_history.json"
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"history must be a non-empty list: {path}")
    settled = [dict(row) for row in rows if row.get("main")]
    if not settled:
        raise ValueError(f"history contains no settled draws: {path}")
    return sorted(settled, key=lambda row: int(str(row["period"])))


def user_fixed_windows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for name in WINDOWS:
        window_rows = window_slice(rows, name)
        if window_rows:
            out.append(summarize_rows("user_fixed", window_rows, fixed_results(window_rows), window=name))
    return out


def window_slice(rows: Sequence[Mapping[str, Any]], name: str) -> Sequence[Mapping[str, Any]]:
    if name == "full":
        return rows
    size = int(name.removeprefix("last"))
    if len(rows) < size:
        return ()
    return rows[-size:]


def fixed_results(rows: Sequence[Mapping[str, Any]]) -> list[bool]:
    return [pool_hit(USER_FIXED_POOLS, row["main"]) for row in rows]


def strategy_comparison(
    rows: Sequence[Mapping[str, Any]],
    targets: Sequence[Mapping[str, Any]],
    config: Config,
    *,
    label: str,
) -> list[dict[str, Any]]:
    summaries = [
        evaluate_strategy(StrategyEval(rows, targets, strategy, label))
        for strategy in strategies()
    ]
    return sorted(summaries, key=lambda row: (-row["hit_count"], row["longest_miss_streak"], row["strategy"]))


def evaluate_strategy(context: StrategyEval) -> dict[str, Any]:
    index_by_period = {str(row["period"]): idx for idx, row in enumerate(context.rows)}
    hits = []
    pool_samples = []
    for draw in context.targets:
        index = index_by_period[str(draw["period"])]
        pools = context.strategy.builder(context.rows, index)
        hits.append(pool_hit(pools, draw["main"]))
        if len(pool_samples) < 3:
            pool_samples.append(format_pools(pools))
    summary = summarize_rows(context.strategy.name, context.targets, hits, window=context.label)
    summary["strategy"] = context.strategy.name
    summary["pool_samples"] = pool_samples
    summary["null_p_value"] = binomial_tail(summary["periods"], summary["hit_count"], random_hit_rate())
    return summary


def strategies() -> tuple[Strategy, ...]:
    items: list[Strategy] = [Strategy("user_fixed_0256_13597_01368", fixed_builder)]
    for window in STRATEGY_WINDOWS:
        items.extend(
            (
                Strategy(f"hot_w{window}", window_builder(window, "hot")),
                Strategy(f"cold_w{window}", window_builder(window, "cold")),
                Strategy(f"gap_w{window}", window_builder(window, "gap")),
            )
        )
    items.append(Strategy("recent_distinct", recent_distinct_builder))
    items.append(Strategy("random_fixed_seed", random_builder))
    return tuple(items)


def fixed_builder(_rows: Sequence[Mapping[str, Any]], _index: int) -> tuple[tuple[int, ...], ...]:
    return USER_FIXED_POOLS


def window_builder(window: int, mode: str) -> PoolBuilder:
    def build(rows: Sequence[Mapping[str, Any]], index: int) -> tuple[tuple[int, ...], ...]:
        if index < window:
            raise ValueError(f"need {window} prior periods, got {index}")
        prior = rows[index - window : index]
        return tuple(select_digits(prior, pos, mode=mode, width=WIDTHS[pos]) for pos in range(3))

    return build


def select_digits(
    prior: Sequence[Mapping[str, Any]],
    position: int,
    *,
    mode: str,
    width: int,
) -> tuple[int, ...]:
    counts = {digit: 0 for digit in DIGITS}
    last_seen = {digit: -1 for digit in DIGITS}
    for offset, row in enumerate(prior):
        digit = int(row["main"][position])
        counts[digit] += 1
        last_seen[digit] = offset
    if mode == "hot":
        ranked = sorted(DIGITS, key=lambda digit: (-counts[digit], digit))
    elif mode == "cold":
        ranked = sorted(DIGITS, key=lambda digit: (counts[digit], digit))
    elif mode == "gap":
        ranked = sorted(DIGITS, key=lambda digit: (last_seen[digit], digit))
    else:
        raise ValueError(f"unknown digit selection mode: {mode}")
    return tuple(ranked[:width])


def recent_distinct_builder(rows: Sequence[Mapping[str, Any]], index: int) -> tuple[tuple[int, ...], ...]:
    if index <= 0:
        raise ValueError("need at least one prior period")
    return tuple(recent_distinct(rows[:index], pos, WIDTHS[pos]) for pos in range(3))


def recent_distinct(
    prior: Sequence[Mapping[str, Any]],
    position: int,
    width: int,
) -> tuple[int, ...]:
    seen: list[int] = []
    for row in reversed(prior):
        digit = int(row["main"][position])
        if digit not in seen:
            seen.append(digit)
        if len(seen) == width:
            return tuple(seen)
    raise ValueError(f"not enough distinct digits for position {position}")


def random_builder(rows: Sequence[Mapping[str, Any]], index: int) -> tuple[tuple[int, ...], ...]:
    seed_period = current_or_next_period(rows, index)
    rng = random.Random(f"stage114_random_{seed_period}")
    pools = []
    for width in WIDTHS:
        digits = list(DIGITS)
        rng.shuffle(digits)
        pools.append(tuple(digits[:width]))
    return tuple(pools)


def current_or_next_period(rows: Sequence[Mapping[str, Any]], index: int) -> str:
    if index < len(rows):
        return str(rows[index]["period"])
    if not rows:
        raise ValueError("random builder needs non-empty history")
    return str(int(str(rows[-1]["period"])) + 1)


def pool_hit(pools: Sequence[Sequence[int]], draw: Sequence[int]) -> bool:
    if len(pools) != 3 or len(draw) != 3:
        raise ValueError("digit3 hit needs 3 position pools and 3 draw digits")
    return all(int(draw[pos]) in set(int(d) for d in pools[pos]) for pos in range(3))


def summarize_rows(
    strategy: str,
    rows: Sequence[Mapping[str, Any]],
    hits: Sequence[bool],
    *,
    window: str,
) -> dict[str, Any]:
    if len(rows) != len(hits):
        raise ValueError("rows and hits length mismatch")
    hit_count = sum(1 for hit in hits if hit)
    periods = len(rows)
    stake = float(periods * ticket_count() * BASE_STAKE)
    gross = float(hit_count * THREED_PRIZES["zhixuan"])
    net = gross - stake
    hit_rate = hit_count / periods if periods else 0.0
    return {
        "strategy": strategy,
        "window": window,
        "periods": periods,
        "first_period": rows[0]["period"] if rows else "",
        "latest_period": rows[-1]["period"] if rows else "",
        "ticket_count": ticket_count(),
        "stake_per_period": ticket_count() * BASE_STAKE,
        "prize_on_hit": THREED_PRIZES["zhixuan"],
        "hit_count": hit_count,
        "hit_rate": round(hit_rate, 8),
        "random_hit_rate": random_hit_rate(),
        "breakeven_hit_rate": breakeven_hit_rate(),
        "lift_vs_random": round(hit_rate - random_hit_rate(), 8),
        "total_stake": round(stake, 4),
        "total_gross": round(gross, 4),
        "total_net": round(net, 4),
        "roi": round(net / stake, 8) if stake else 0.0,
        "longest_miss_streak": longest_miss_streak(hits),
        "recent_hits": recent_hits(rows, hits),
    }


def ticket_count() -> int:
    return math.prod(WIDTHS)


def random_hit_rate() -> float:
    return math.prod(width / len(DIGITS) for width in WIDTHS)


def breakeven_hit_rate() -> float:
    stake = ticket_count() * BASE_STAKE
    return float(stake / THREED_PRIZES["zhixuan"])


def longest_miss_streak(hits: Sequence[bool]) -> int:
    longest = current = 0
    for hit in hits:
        current = 0 if hit else current + 1
        longest = max(longest, current)
    return longest


def recent_hits(rows: Sequence[Mapping[str, Any]], hits: Sequence[bool]) -> list[dict[str, str]]:
    out = []
    for row, hit in zip(rows, hits, strict=True):
        if hit:
            out.append({"period": str(row["period"]), "draw": "".join(str(d) for d in row["main"])})
    return out[-10:]


def binomial_tail(periods: int, hits: int, probability: float) -> float:
    if hits <= 0:
        return 1.0
    if hits > periods:
        raise ValueError(f"hits cannot exceed periods: {hits}>{periods}")
    mass = (1.0 - probability) ** periods
    total = 0.0
    for k in range(0, periods + 1):
        if k >= hits:
            total += mass
        if k < periods:
            mass *= (periods - k) / (k + 1) * probability / (1.0 - probability)
    return round(min(1.0, max(0.0, total)), 8)


def forward_pools(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    index = len(rows)
    out = {}
    for strategy in strategies():
        pools = strategy.builder(rows, index)
        out[strategy.name] = {
            "pools": format_pools(pools),
            "ticket_count": ticket_count(),
            "stake": ticket_count() * BASE_STAKE,
        }
    return out


def format_pools(pools: Sequence[Sequence[int]]) -> dict[str, str]:
    return {name: "".join(str(d) for d in pools[idx]) for idx, name in enumerate(POSITION_NAMES)}


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage114_digit3_positional_fushi",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "lotteries": list(reports),
        "verdict": verdict(reports),
    }


def verdict(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    user_rows = [row for rep in reports for row in rep["user_fixed_windows"] if row["window"] == "last720"]
    max_hit_rate = max((row["hit_rate"] for row in user_rows), default=0.0)
    return {
        "production_allowed": False,
        "user_fixed_verdict": (
            "user fixed positional fushi stays near the 10% random hit-rate; "
            "it does not approach the 19.23% breakeven hit-rate"
        ),
        "max_user_fixed_last720_hit_rate": round(max_hit_rate, 8),
        "recommendation": "use as cost-controlled entertainment only; keep digit3 strategies shadow-only",
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "lotteries": list(config.lotteries),
        "output_dir": str(config.output_dir),
        "recent_periods": config.recent_periods,
        "long_periods": config.long_periods,
        "ticket_widths": list(WIDTHS),
        "ticket_count": ticket_count(),
        "stake_per_period": ticket_count() * BASE_STAKE,
        "prize_on_hit": THREED_PRIZES["zhixuan"],
        "random_hit_rate": random_hit_rate(),
        "breakeven_hit_rate": breakeven_hit_rate(),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage114_digit3_positional_fushi_report.json", dict(payload))
    (output_dir / "stage114_digit3_positional_fushi_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d,pl3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recent-periods", type=int, default=RECENT_PERIODS)
    parser.add_argument("--long-periods", type=int, default=LONG_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    lotteries = tuple(part.strip() for part in args.lotteries.split(",") if part.strip())
    return Config(lotteries, args.output_dir, int(args.recent_periods), int(args.long_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
