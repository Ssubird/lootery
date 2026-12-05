"""Stage119 - adaptive prediction across lottery-specific play types."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations, product
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.multi_lottery import builders, evaluation as ev, history, plays
from co_data_mingpan.multi_lottery.plays import PlayConfig
from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES, get_spec
from experiments.stage119_multi_play_adaptive_prediction.model import (
    DIGIT_MIXED_RULES, DIGIT_RULES, EVAL_PERIODS, SET_RULES, SPECIAL_RULES,
    TICKET_PREVIEW, TOP_ROWS, TUNE_PERIODS, WINDOWS, Candidate, Config, SegmentResult,
)
from experiments.stage119_multi_play_adaptive_prediction.ranking import (
    DigitPoolRequest, GroupDigitRequest, ZoneRankRequest, digit_position_pools,
    group_digit_pool, pool_text, ranked_zone_pool,
)
from experiments.stage119_multi_play_adaptive_prediction.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v159_stage119_multi_play_adaptive_prediction_20260604"
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_rows(lottery)
    tune_indices, eval_indices = segment_indices(rows, config)
    candidates = candidates_for(lottery)
    evaluated = [
        evaluate_candidate(candidate, rows, tune_indices=tune_indices, eval_indices=eval_indices)
        for candidate in candidates
    ]
    ranked = sorted(evaluated, key=rank_key, reverse=True)
    selected = ranked[0]
    selected_candidate = candidate_by_name(candidates, str(selected["name"]))
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(candidates),
        "tune_scope": scope(rows, tune_indices),
        "eval_scope": scope(rows, eval_indices),
        "selected": selected,
        "top_by_tune": ranked[:TOP_ROWS],
        "top_by_eval_diagnostic": sorted(evaluated, key=eval_rank_key, reverse=True)[:TOP_ROWS],
        "forward": forward_prediction(selected_candidate, rows),
        "verdict": verdict(selected),
    }


def load_rows(lottery: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{lottery}_history.json"
    rows = [row for row in history.load_existing(path) if row.get("main")]
    if not rows:
        raise ValueError(f"history has no settled rows: {path}")
    return sorted(rows, key=lambda row: int(str(row["period"])))


def segment_indices(rows: Sequence[Mapping[str, Any]], config: Config) -> tuple[tuple[int, ...], tuple[int, ...]]:
    tune_start = len(rows) - config.eval_periods - config.tune_periods
    eval_start = len(rows) - config.eval_periods
    if tune_start < max(WINDOWS):
        raise ValueError(f"not enough history: rows={len(rows)}, tune_start={tune_start}")
    return tuple(range(tune_start, eval_start)), tuple(range(eval_start, len(rows)))


def candidates_for(lottery: str) -> tuple[Candidate, ...]:
    key = get_spec(lottery).key
    if key in ("ssq", "7lc", "dlt"):
        return catalog_candidates(key)
    if key in ("3d", "pl3"):
        return digit3_candidates(key)
    if key == "pl5":
        return pl5_candidates()
    raise ValueError(f"unsupported lottery: {lottery}")


def catalog_candidates(lottery: str) -> tuple[Candidate, ...]:
    rows: list[Candidate] = []
    for cfg in plays.plays_for(lottery):
        main_rules = SET_RULES
        special_rules = SPECIAL_RULES if lottery in ("ssq", "dlt") else ("",)
        for window in WINDOWS:
            for main_rule in main_rules:
                for special_rule in special_rules:
                    rows.append(catalog_candidate(cfg, window=window, main_rule=main_rule, special_rule=special_rule))
    return tuple(rows)


def catalog_candidate(
    cfg: PlayConfig,
    *,
    window: int,
    main_rule: str,
    special_rule: str,
) -> Candidate:
    suffix = f"w{window}_{main_rule}" + (f"-{special_rule}" if special_rule else "")
    return Candidate(
        lottery=cfg.lottery,
        name=f"{cfg.lottery}_{slug(cfg.play)}_{suffix}",
        family="catalog",
        play=cfg.play,
        mode=cfg.mode,
        window=window,
        main_rule=main_rule,
        special_rule=special_rule,
        play_config=cfg,
    )


def digit3_candidates(lottery: str) -> tuple[Candidate, ...]:
    rows: list[Candidate] = []
    for window in WINDOWS:
        for rules in digit_rule_sets():
            rows.extend(digit_position_candidates(lottery, window, rules))
        for rule in ("hot", "cold", "gap", "recent", "neighbor", "mirror", "sum_mod"):
            rows.extend(zuxuan_candidates(lottery, window, rule))
    return tuple(rows)


def digit_position_candidates(lottery: str, window: int, rules: tuple[str, str, str]) -> list[Candidate]:
    widths_list = ((3, 3, 3), (4, 4, 4), (6, 6, 6), (8, 3, 8))
    return [
        Candidate(
            lottery=lottery,
            name=f"{lottery}_zhixuan_pos_{width_label(widths)}_w{window}_{'-'.join(rules)}",
            family="digit_pos",
            play="直选位置复式",
            mode="zhixuan_pos",
            window=window,
            position_rules=rules,
            widths=widths,
        )
        for widths in widths_list
    ]


def zuxuan_candidates(lottery: str, window: int, rule: str) -> list[Candidate]:
    rows: list[Candidate] = []
    for size in (4, 5, 6, 7):
        rows.append(Candidate(lottery=lottery, name=f"{lottery}_zu3_{size}码_w{window}_{rule}", family="zu3", play="组选三复式", mode="zu3", window=window, main_rule=rule, pool_size=size))
    for size in (5, 6, 7, 8):
        rows.append(Candidate(lottery=lottery, name=f"{lottery}_zu6_{size}码_w{window}_{rule}", family="zu6", play="组选六复式", mode="zu6", window=window, main_rule=rule, pool_size=size))
    return rows


def pl5_candidates() -> tuple[Candidate, ...]:
    rows: list[Candidate] = []
    for window in WINDOWS:
        for rules in ((rule,) * 5 for rule in DIGIT_RULES):
            for widths in ((2, 2, 2, 2, 2), (3, 3, 3, 3, 3), (4, 3, 3, 3, 3)):
                rows.append(
                    Candidate(lottery="pl5", name=f"pl5_pos_{width_label(widths)}_w{window}_{'-'.join(rules)}", family="pl5_pos", play="排列五位置复式", mode="pl5_pos", window=window, position_rules=rules, widths=widths)
                )
    return tuple(rows)


def digit_rule_sets() -> tuple[tuple[str, str, str], ...]:
    return tuple((rule, rule, rule) for rule in DIGIT_RULES) + DIGIT_MIXED_RULES


def evaluate_candidate(
    candidate: Candidate,
    rows: Sequence[Mapping[str, Any]],
    *,
    tune_indices: Sequence[int],
    eval_indices: Sequence[int],
) -> dict[str, Any]:
    tune = summarize(candidate, rows, tune_indices)
    eval_row = summarize(candidate, rows, eval_indices)
    return {
        **candidate_payload(candidate),
        "ticket_count": eval_row.avg_ticket_count,
        "tune": segment_payload(tune),
        "eval": segment_payload(eval_row),
        "selection_score": selection_score(tune),
    }


def summarize(candidate: Candidate, rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> SegmentResult:
    stakes: list[float] = []
    grosses: list[float] = []
    hits = 0
    for index in indices:
        result = evaluate_period(candidate, rows, index)
        stakes.append(result.stake)
        grosses.append(result.gross_prize)
        hits += int(result.gross_prize > 0)
    stake = float(sum(stakes))
    gross = float(sum(grosses))
    net = gross - stake
    return SegmentResult(len(indices), hits, stake, gross, net, net / stake if stake else 0.0, hits / len(indices), stake / BASE_STAKE / len(indices))


def evaluate_period(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    if candidate.family == "catalog":
        return evaluate_catalog(candidate, rows, index)
    if candidate.family == "digit_pos":
        return evaluate_digit_pos(candidate, rows, index)
    if candidate.family == "zu3":
        return evaluate_zu3(candidate, rows, index)
    if candidate.family == "zu6":
        return evaluate_zu6(candidate, rows, index)
    if candidate.family == "pl5_pos":
        return evaluate_pl5(candidate, rows, index)
    raise ValueError(f"unknown candidate family: {candidate.family}")


def evaluate_catalog(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    spec = get_spec(candidate.lottery)
    cfg = require_config(candidate)
    draw = rows[index]
    main_pool = ranked_zone_pool(
        rows,
        index,
        ZoneRankRequest(spec, spec.main_zone.name, main_pool_size(cfg), candidate.main_rule, candidate.window),
    )
    special_pool = special_pool_for(candidate, rows, index, cfg=cfg)
    result = builders.evaluate_config(
        cfg,
        red_pool=main_pool,
        blue_pool=special_pool,
        draw_main=draw["main"],
        draw_special=draw.get("special"),
        draw_back=draw.get("back"),
    )
    if result is None:
        raise ValueError(f"candidate failed to build tickets: {candidate.name}")
    return result


def special_pool_for(
    candidate: Candidate,
    rows: Sequence[Mapping[str, Any]],
    index: int,
    *,
    cfg: PlayConfig,
) -> list[int]:
    spec = get_spec(candidate.lottery)
    if spec.key == "7lc":
        return []
    if spec.special_zone is None:
        return []
    size = int(cfg.params.get("back_pool") or cfg.params.get("blue_pool") or spec.special_zone.pick)
    return ranked_zone_pool(
        rows,
        index,
        ZoneRankRequest(spec, spec.special_zone.name, size, candidate.special_rule, candidate.window),
    )


def evaluate_digit_pos(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    pools = digit_position_pools(rows, index, digit_pool_request(candidate))
    return plays.evaluate_positional_3d(pools, rows[index]["main"])


def evaluate_pl5(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    pools = digit_position_pools(rows, index, digit_pool_request(candidate))
    tickets = [tuple(int(digit) for digit in combo) for combo in product(*pools)]
    return ev.evaluate_pl5_zhixuan(tickets, rows[index]["main"])


def evaluate_zu3(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    pool = group_digit_pool(rows, index, group_digit_request(candidate))
    draw = tuple(int(digit) for digit in rows[index]["main"])
    structure = draw_structure(draw)
    stake = len(pool) * (len(pool) - 1) * BASE_STAKE
    hit = structure == "zu3" and set(draw).issubset(set(pool))
    gross = THREED_PRIZES["zu3"] if hit else 0.0
    return result_from(stake, gross, "组选三346" if hit else "")


def evaluate_zu6(candidate: Candidate, rows: Sequence[Mapping[str, Any]], index: int) -> ev.TicketSetResult:
    pool = group_digit_pool(rows, index, group_digit_request(candidate))
    groups = [frozenset(combo) for combo in combinations(pool, 3)]
    return ev.evaluate_3d_zuxuan(groups, rows[index]["main"], mode="zu6")


def digit_pool_request(candidate: Candidate) -> DigitPoolRequest:
    return DigitPoolRequest(tuple(int(value) for value in candidate.widths), tuple(candidate.position_rules), candidate.window)


def group_digit_request(candidate: Candidate) -> GroupDigitRequest:
    return GroupDigitRequest(candidate.pool_size, candidate.main_rule, candidate.window)


def forward_prediction(candidate: Candidate, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pools = forward_pools(candidate, rows)
    tickets = forward_tickets(candidate, pools)
    return {
        "target_period": str(int(rows[-1]["period"]) + 1),
        "play": candidate.play,
        "action": candidate.name,
        "ticket_count": len(tickets),
        "stake_per_period": len(tickets) * BASE_STAKE,
        "pools": pools,
        "ticket_preview": tickets[:TICKET_PREVIEW],
    }


def forward_pools(candidate: Candidate, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    index = len(rows)
    if candidate.family == "catalog":
        cfg = require_config(candidate)
        spec = get_spec(candidate.lottery)
        main = ranked_zone_pool(
            rows,
            index,
            ZoneRankRequest(spec, spec.main_zone.name, main_pool_size(cfg), candidate.main_rule, candidate.window),
        )
        pools = {spec.main_zone.name: set_pool_text(main)}
        if spec.key in ("ssq", "dlt"):
            pools[spec.special_zone.name] = set_pool_text(special_pool_for(candidate, rows, index, cfg=cfg))  # type: ignore[union-attr]
        return pools
    if candidate.family in ("digit_pos", "pl5_pos"):
        pos = digit_position_pools(rows, index, digit_pool_request(candidate))
        return {f"pos{offset + 1}": pool_text(pool) for offset, pool in enumerate(pos)}
    pool = group_digit_pool(rows, index, group_digit_request(candidate))
    return {"digits": pool_text(pool)}


def forward_tickets(candidate: Candidate, pools: Mapping[str, str]) -> list[str]:
    if candidate.family == "catalog":
        return forward_catalog_tickets(candidate, pools)
    parsed = [parse_pool_value(value) for value in pools.values()]
    if candidate.family in ("digit_pos", "pl5_pos"):
        return ["".join(str(digit) for digit in combo) for combo in product(*parsed)]
    if candidate.family == "zu3":
        return [f"{a}{a}{b}/{a}{b}{b}" for a, b in combinations(parsed[0], 2)]
    if candidate.family == "zu6":
        return ["".join(str(digit) for digit in combo) for combo in combinations(parsed[0], 3)]
    return ["/".join(str(digit) for digit in combo) for combo in product(*parsed)]


def parse_pool_value(value: str) -> list[int]:
    if "," in value:
        return [int(part) for part in value.split(",") if part]
    return [int(ch) for ch in value]


def forward_catalog_tickets(candidate: Candidate, pools: Mapping[str, str]) -> list[str]:
    cfg = require_config(candidate)
    spec = get_spec(candidate.lottery)
    main = parse_set_pool(pools[spec.main_zone.name])
    if spec.key in ("ssq", "7lc"):
        return two_zone_ticket_strings(spec, cfg, main, pools=pools)
    if spec.key == "dlt":
        return dlt_ticket_strings(cfg, main, parse_set_pool(pools[spec.special_zone.name]))  # type: ignore[union-attr]
    raise ValueError(f"unsupported catalog forward: {candidate.name}")


def two_zone_ticket_strings(spec: Any, cfg: PlayConfig, main: list[int], *, pools: Mapping[str, str]) -> list[str]:
    main_tickets = main_ticket_combos(cfg, main, spec.main_zone.pick)
    if spec.key == "7lc":
        return [set_ticket_text(ticket) for ticket in main_tickets]
    blue = parse_set_pool(pools[spec.special_zone.name])  # type: ignore[union-attr]
    return [f"{set_ticket_text(red)}+{number_text(ball)}" for red in main_tickets for ball in blue]


def dlt_ticket_strings(cfg: PlayConfig, front: list[int], back: list[int]) -> list[str]:
    front_tickets = dlt_front_tickets(cfg, front)
    back_size = int(cfg.params["back_pool"])
    back_tickets = list(combinations(back[:back_size], 2))
    return [f"{set_ticket_text(front_ticket)}+{set_ticket_text(back_ticket)}" for front_ticket in front_tickets for back_ticket in back_tickets]


def main_ticket_combos(cfg: PlayConfig, pool: list[int], pick: int) -> list[tuple[int, ...]]:
    p = cfg.params
    if cfg.mode == "single":
        return [tuple(pool[:pick])]
    if cfg.mode == "fushi":
        size = int(p.get("red_pool") or p.get("pool"))
        return list(combinations(pool[:size], pick))
    if cfg.mode == "wheel_cover":
        size = int(p.get("red_pool") or p.get("pool"))
        return [tuple(ticket) for ticket in plays.cover_tickets_on_pool(pool[:size], k=pick, t=int(p["guarantee"]))]
    if cfg.mode == "dantuo":
        dan, tuo = int(p["dan"]), int(p["tuo"])
        return [tuple(sorted((*pool[:dan], *combo))) for combo in combinations(pool[dan:dan + tuo], pick - dan)]
    raise ValueError(f"unsupported main ticket mode: {cfg.mode}")


def dlt_front_tickets(cfg: PlayConfig, pool: list[int]) -> list[tuple[int, ...]]:
    p = cfg.params
    mode = str(p["front_mode"])
    size = int(p["front_pool"])
    if mode == "single":
        return [tuple(pool[:5])]
    if mode == "fushi":
        return list(combinations(pool[:size], 5))
    if mode == "wheel":
        return [tuple(ticket) for ticket in plays.cover_tickets_on_pool(pool[:size], k=5, t=int(p["guarantee"]))]
    if mode == "dantuo":
        dan, tuo = int(p["dan"]), int(p["tuo"])
        return [tuple(sorted((*pool[:dan], *combo))) for combo in combinations(pool[dan:dan + tuo], 5 - dan)]
    raise ValueError(f"unsupported dlt front mode: {mode}")


def parse_set_pool(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part]


def set_pool_text(pool: Sequence[int]) -> str:
    return ",".join(number_text(value) for value in pool)


def set_ticket_text(ticket: Sequence[int]) -> str:
    return " ".join(number_text(value) for value in ticket)


def number_text(value: int) -> str:
    return str(int(value)).zfill(2)


def main_pool_size(cfg: PlayConfig) -> int:
    p = cfg.params
    return int(p.get("front_pool") or p.get("red_pool") or p.get("pool") or p.get("dan", 0) + p.get("tuo", 0) or 0)


def require_config(candidate: Candidate) -> PlayConfig:
    if candidate.play_config is None:
        raise ValueError(f"candidate lacks play_config: {candidate.name}")
    return candidate.play_config


def segment_payload(row: SegmentResult) -> dict[str, Any]:
    return {
        "periods": row.periods,
        "hit_count": row.hit_count,
        "total_stake": round(row.total_stake, 4),
        "total_gross": round(row.total_gross, 4),
        "total_net": round(row.total_net, 4),
        "roi": round(row.roi, 8),
        "payout_rate": round(row.payout_rate, 8),
        "avg_ticket_count": round(row.avg_ticket_count, 4),
    }


def candidate_payload(candidate: Candidate) -> dict[str, Any]:
    return {
        "name": candidate.name,
        "lottery": candidate.lottery,
        "family": candidate.family,
        "play": candidate.play,
        "mode": candidate.mode,
        "window": candidate.window,
        "main_rule": candidate.main_rule,
        "special_rule": candidate.special_rule,
        "position_rules": list(candidate.position_rules),
        "widths": list(candidate.widths),
        "pool_size": candidate.pool_size,
    }


def selection_score(row: SegmentResult) -> float:
    return row.roi + row.payout_rate * 0.05


def rank_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    tune = row["tune"]
    return (float(row["selection_score"]), float(tune["total_net"]), -float(row["ticket_count"]))


def eval_rank_key(row: Mapping[str, Any]) -> tuple[float, float]:
    eval_row = row["eval"]
    return (float(eval_row["roi"]), float(eval_row["total_net"]))


def verdict(selected: Mapping[str, Any]) -> dict[str, Any]:
    eval_row = selected["eval"]
    return {
        "production_allowed": False,
        "selected_eval_roi": eval_row["roi"],
        "selected_eval_net": eval_row["total_net"],
        "recommendation": "play-specific prediction is shadow-only; use OOS metrics before any paid use",
    }


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage119_multi_play_adaptive_prediction",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "lotteries": list(config.lotteries),
            "output_dir": str(config.output_dir),
            "tune_periods": config.tune_periods,
            "eval_periods": config.eval_periods,
        },
        "lotteries": list(reports),
        "verdict": overall_verdict(),
    }


def overall_verdict() -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "Stage119 finishes the first adaptive pass over lottery-specific play families",
        "known_risk": "large multi-play searches create selection pressure; final OOS rows are audit evidence, not guaranteed edge",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage119_multi_play_adaptive_prediction_report.json", dict(payload))
    (output_dir / "stage119_multi_play_adaptive_prediction_summary.md").write_text(markdown(payload), encoding="utf-8")


def slug(value: str) -> str:
    return value.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "p").replace("×", "x").replace("/", "_")


def width_label(widths: Sequence[int]) -> str:
    return "x".join(str(value) for value in widths)


def result_from(stake: float, gross: float, best_tier: str) -> ev.TicketSetResult:
    bet_count = int(round(stake / BASE_STAKE))
    net = gross - stake
    return ev.TicketSetResult(bet_count, stake, gross, net, net / stake if stake else 0.0, best_tier, int(gross > 0))


def draw_structure(draw: Sequence[int]) -> str:
    counts = sorted([list(draw).count(digit) for digit in set(draw)], reverse=True)
    if counts[0] == 3:
        return "leopard"
    return "zu3" if counts[0] == 2 else "zu6"


def candidate_by_name(candidates: Sequence[Candidate], name: str) -> Candidate:
    for candidate in candidates:
        if candidate.name == name:
            return candidate
    raise ValueError(f"candidate not found: {name}")


def scope(rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> dict[str, Any]:
    return {"periods": len(indices), "first_period": rows[indices[0]]["period"], "latest_period": rows[indices[-1]]["period"]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="ssq,3d,7lc,dlt,pl3,pl5")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tune-periods", type=int, default=TUNE_PERIODS)
    parser.add_argument("--eval-periods", type=int, default=EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        lotteries=tuple(part.strip() for part in args.lotteries.split(",") if part.strip()),
        output_dir=args.output_dir,
        tune_periods=args.tune_periods,
        eval_periods=args.eval_periods,
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
