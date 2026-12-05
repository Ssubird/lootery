"""Strict walk-forward compression of focused top-five anchor bands into six numbers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json

UNIVERSE = tuple(range(1, 81))
HISTORY_WINDOWS = (20, 50)


@dataclass(frozen=True)
class AnchorCase:
    period: str
    anchors: tuple[int, ...]
    actual: frozenset[int]


@dataclass(frozen=True)
class Config:
    representative: str
    supplement: str


def run(focused_anchor_path: Path, history_path: Path, output_path: Path) -> dict[str, object]:
    focused_anchor = read_json(focused_anchor_path)
    history = history_rows(read_json(history_path))
    cases = anchor_cases(focused_anchor)
    configs = tuple(
        Config(representative, supplement)
        for representative in ("center", "hot20", "cold50", "repeat_prev", "omission", "learned_offset")
        for supplement in ("cold50", "hot20", "prev_neighbor", "omission")
    )
    rows = [evaluate_config(config, cases, history) for config in configs]
    ranked = sorted(rows, key=lambda row: rank_key(row), reverse=True)
    current_anchors = tuple(int(value) for value in focused_anchor["recommendation"]["best_top5_current"]["anchors"])
    latest_period = max(history, key=int)
    current_history = tuple(history[period] for period in sorted(history, key=int))
    best_config = Config(ranked[0]["representative"], ranked[0]["supplement"])
    current_ticket = build_ticket(best_config, current_anchors, current_history, cases)
    payload = {
        "experiment": "anchor_band_compression",
        "method": "strict walk-forward over focused-anchor top5 rows; target actual excluded from selection",
        "scope": {"periods": len(cases), "first": cases[0].period, "last": cases[-1].period},
        "random_expected_hits": 1.5,
        "leaderboard": ranked,
        "current": {
            "after_period": latest_period,
            "target_period": str(int(latest_period) + 1),
            "anchors": list(current_anchors),
            "config": best_config.__dict__,
            "ticket6": list(current_ticket),
            "copy_text": "-".join(f"{number:02d}" for number in current_ticket),
        },
    }
    write_json(output_path, payload)
    return payload


def anchor_cases(focused_anchor: Mapping[str, object]) -> tuple[AnchorCase, ...]:
    top5 = focused_anchor["strategies"]["anchor_first_static_spread"]["top5"]
    rows = top5.get("audit_rows") or top5["recent_rows"]
    cases = []
    for row in rows:
        anchors = tuple(int(anchor["number"]) for anchor in row["anchors"])
        cases.append(AnchorCase(str(row["period"]), anchors, frozenset(int(n) for n in row["actual"])))
    return tuple(sorted(cases, key=lambda row: int(row.period)))


def history_rows(payload: object) -> dict[str, frozenset[int]]:
    if not isinstance(payload, list):
        raise TypeError("Keno8 history must be a list")
    return {str(row["period"]): frozenset(int(number) for number in row["numbers"]) for row in payload}


def evaluate_config(
    config: Config,
    cases: Sequence[AnchorCase],
    history: Mapping[str, frozenset[int]],
) -> dict[str, object]:
    periods = sorted(history, key=int)
    period_index = {period: index for index, period in enumerate(periods)}
    hits = []
    tickets = []
    for case_index, case in enumerate(cases):
        prior_periods = periods[: period_index[case.period]]
        prior_draws = tuple(history[period] for period in prior_periods)
        ticket = build_ticket(config, case.anchors, prior_draws, cases[:case_index])
        tickets.append({"period": case.period, "ticket": list(ticket), "hits": len(set(ticket) & case.actual)})
        hits.append(tickets[-1]["hits"])
    split = max(1, len(hits) - 12)
    return {
        **config.__dict__,
        "n": len(hits),
        "avg_hits": round(sum(hits) / len(hits), 6),
        "lift_vs_random": round(sum(hits) / len(hits) - 1.5, 6),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "zero": sum(hit == 0 for hit in hits),
        "development_avg": round(sum(hits[:split]) / split, 6),
        "development_ge3": sum(hit >= 3 for hit in hits[:split]),
        "development_ge4": sum(hit >= 4 for hit in hits[:split]),
        "development_zero": sum(hit == 0 for hit in hits[:split]),
        "held_out_n": len(hits[split:]),
        "held_out_avg": round(sum(hits[split:]) / max(1, len(hits[split:])), 6),
        "held_out_ge3": sum(hit >= 3 for hit in hits[split:]),
        "last12_hits": hits[-12:],
        "rows": tickets,
    }


def build_ticket(
    config: Config,
    anchors: Sequence[int],
    prior_draws: Sequence[frozenset[int]],
    prior_cases: Sequence[AnchorCase],
) -> tuple[int, ...]:
    rankers = draw_rankings(prior_draws)
    selected = []
    for anchor in anchors:
        band = tuple(number for number in (anchor - 1, anchor, anchor + 1) if number in UNIVERSE)
        selected.append(select_representative(config.representative, anchor, band, rankers, prior_draws, prior_cases))
    selected = unique(selected)
    supplement_ranking = supplement_rank(config.supplement, rankers, prior_draws, anchors)
    selected.extend(number for number in supplement_ranking if number not in selected)
    return tuple(sorted(selected[:6]))


def select_representative(
    method: str,
    anchor: int,
    band: Sequence[int],
    rankers: Mapping[str, Sequence[int]],
    prior_draws: Sequence[frozenset[int]],
    prior_cases: Sequence[AnchorCase],
) -> int:
    if method == "center":
        return anchor
    if method == "repeat_prev":
        previous = prior_draws[-1]
        repeated = [number for number in band if number in previous]
        return repeated[0] if repeated else anchor
    if method == "learned_offset":
        offset = learned_offset(anchor, prior_cases)
        candidate = anchor + offset
        return candidate if candidate in band else anchor
    ranking = rankers[method]
    return min(band, key=lambda number: ranking.index(number))


def learned_offset(anchor: int, prior_cases: Sequence[AnchorCase]) -> int:
    scores = Counter({-1: 0, 0: 0, 1: 0})
    nearby = 0
    for case in prior_cases[-20:]:
        for old_anchor in case.anchors:
            if abs(old_anchor - anchor) > 12:
                continue
            nearby += 1
            for offset in (-1, 0, 1):
                scores[offset] += int(old_anchor + offset in case.actual)
    return max((-1, 0, 1), key=lambda offset: (scores[offset], -abs(offset), -offset)) if nearby else 0


def draw_rankings(prior_draws: Sequence[frozenset[int]]) -> dict[str, tuple[int, ...]]:
    hot = frequency_ranking(prior_draws, HISTORY_WINDOWS[0], reverse=True)
    cold = frequency_ranking(prior_draws, HISTORY_WINDOWS[1], reverse=False)
    omission = omission_ranking(prior_draws)
    return {"hot20": hot, "cold50": cold, "omission": omission}


def frequency_ranking(
    prior_draws: Sequence[frozenset[int]], window: int, *, reverse: bool
) -> tuple[int, ...]:
    counts = Counter(number for draw in prior_draws[-window:] for number in draw)
    return tuple(sorted(UNIVERSE, key=lambda number: ((-counts[number] if reverse else counts[number]), number)))


def omission_ranking(prior_draws: Sequence[frozenset[int]]) -> tuple[int, ...]:
    last_seen = {number: -1 for number in UNIVERSE}
    for index, draw in enumerate(prior_draws):
        for number in draw:
            last_seen[number] = index
    return tuple(sorted(UNIVERSE, key=lambda number: (last_seen[number], number)))


def supplement_rank(
    method: str,
    rankers: Mapping[str, Sequence[int]],
    prior_draws: Sequence[frozenset[int]],
    anchors: Sequence[int],
) -> tuple[int, ...]:
    if method != "prev_neighbor":
        return tuple(rankers[method])
    score = Counter()
    previous = prior_draws[-1]
    for number in previous:
        for candidate in (number - 1, number + 1):
            if candidate in UNIVERSE and all(abs(candidate - anchor) > 1 for anchor in anchors):
                score[candidate] += 1
    hot = {number: index for index, number in enumerate(rankers["hot20"])}
    return tuple(sorted(UNIVERSE, key=lambda number: (-score[number], hot[number], number)))


def unique(values: Sequence[int]) -> list[int]:
    return list(dict.fromkeys(int(value) for value in values))


def rank_key(row: Mapping[str, object]) -> tuple[float, int, int, int]:
    return (
        float(row["development_avg"]),
        int(row["development_ge3"]),
        int(row["development_ge4"]),
        -int(row["development_zero"]),
    )
