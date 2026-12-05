"""Stage144: refresh overfit rule cards and emit the next Keno8 ticket pool."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping

from reporting import build_summary

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent

HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
DAILY_PATH = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
RESULT_PATH = DIR / "rolling_overfit_rule_refresh.json"
SUMMARY_PATH = DIR / "summary.md"

MAX_NUMBER = 80
DRAW_SIZE = 20
NO_RECENT_GAP = 999
MIN_HISTORY_INDEX = 40
OVERFIT_WINDOW = 240
MAX_ATOMS_PER_RULE = 3
TOP_RULE_COUNT = 18
MIN_ACTIVE_PERIODS = 40
MIN_RULE_POOL_SIZE = 4
MAX_RULE_POOL_SIZE = 16
TARGET_RULE_POOL_SIZE = 10.0
OUTPUT_POOL_SIZE = 12
DIRECT_TICKET_SIZE = 6
MIN_DIRECT_POOL_SIZE = 6
DERIVED_UNIVERSE_LIMIT = 24
ANCHOR_POOL_SIZE = 12
COVER_BUDGETS = (6, 10)
RULE_CARD_QUOTA = 2
TAIL20_HOT_THRESHOLD = 48
TAIL20_COLD_THRESHOLD = 32
ZONE20_HOT_THRESHOLD = 60
ZONE20_COLD_THRESHOLD = 40

SCORE_GE5_WEIGHT = 8.0
SCORE_GE4_WEIGHT = 2.5
SCORE_AVG_HIT_WEIGHT = 5.0
SCORE_LIFT_WEIGHT = 8.0
SCORE_ACTIVE_WEIGHT = 2.0
SCORE_SIZE_PENALTY = 0.08

STAGE140_SOURCE_RULES = (
    ("neighbor2", (-2, 2), 1.22),
    ("tail10", (-10, 10), 1.12),
    ("tail20", (-20, 20), 1.08),
    ("neighbor1", (-1, 1), 1.02),
    ("mirror", (0,), 0.82),
)


@dataclass(frozen=True)
class Draw:
    period: str
    date: str
    numbers: frozenset[int]


@dataclass(frozen=True)
class Atom:
    name: str
    label: str
    predicate: Callable[[Mapping[str, int]], bool]


@dataclass(frozen=True)
class Frame:
    index: int
    period: str
    prev_period: str
    previous: frozenset[int]
    features: Mapping[int, Mapping[str, int]]
    atom_sets: Mapping[str, frozenset[int]]


@dataclass(frozen=True)
class FeatureContext:
    history: list[Draw]
    counts: Mapping[int, Counter[int]]
    relation_sets: Mapping[str, frozenset[int]]
    previous_tail_counts: Counter[int]
    previous_zone_counts: Counter[int]
    tail20_counts: Counter[int]
    zone20_counts: Counter[int]


@dataclass(frozen=True)
class RuleMetrics:
    active_periods: int
    avg_size: float
    avg_hits: float
    precision: float
    lift: float
    ge4: int
    ge5: int
    score: float


@dataclass(frozen=True)
class RuleCandidate:
    atoms: tuple[str, ...]
    label: str
    metrics: RuleMetrics


@dataclass(frozen=True)
class Universe:
    line_pools: tuple[dict, ...]
    anchors: tuple[dict, ...]
    derived: tuple[dict, ...]
    numbers: frozenset[int]


@dataclass(frozen=True)
class PayloadInputs:
    draws: list[Draw]
    daily: Mapping[str, object]
    atoms: tuple[Atom, ...]
    rules: list[RuleCandidate]
    current_rows: list[dict]
    universe: Universe
    pool: list[int]
    tickets: dict


def main() -> None:
    draws = load_draws(HISTORY_PATH)
    daily = load_json(DAILY_PATH)
    atoms = make_atoms()
    train_frames = build_training_frames(draws, atoms)
    rules = search_rules(train_frames, draws, atoms)
    current_frame = build_frame(draws, target_period(daily), atoms)
    universe = build_current_universe(daily)
    current_rows = current_rule_rows(rules, current_frame)
    pool = output_pool(current_rows, universe)
    tickets = ticket_payload(pool)
    payload = build_payload(PayloadInputs(draws, daily, atoms, rules, current_rows, universe, pool, tickets))
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def load_draws(path: Path) -> list[Draw]:
    rows = load_json(path)
    if not isinstance(rows, list) or len(rows) <= MIN_HISTORY_INDEX:
        raise ValueError(f"history rows must exceed {MIN_HISTORY_INDEX}: {path}")
    draws = [parse_draw(row) for row in rows]
    return sorted(draws, key=lambda row: int(row.period))


def parse_draw(row: Mapping[str, object]) -> Draw:
    period = str(row.get("period") or "")
    raw_numbers = row.get("numbers")
    if not period or not isinstance(raw_numbers, list):
        raise ValueError(f"invalid draw row: {row}")
    numbers = frozenset(int(number) for number in raw_numbers)
    if len(numbers) != DRAW_SIZE or any(not in_range(number) for number in numbers):
        raise ValueError(f"invalid numbers for period {period}: {raw_numbers}")
    return Draw(period=period, date=str(row.get("date") or ""), numbers=numbers)


def load_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def target_period(daily: Mapping[str, object]) -> str:
    target = daily.get("target")
    if not isinstance(target, Mapping) or not target.get("period"):
        raise ValueError("daily report missing target.period")
    return str(target["period"])


def make_atoms() -> tuple[Atom, ...]:
    return (
        Atom("prev_repeat", "上期重号", lambda f: f["prev"] == 1),
        Atom("prev_neighbor1", "上期邻1", lambda f: f["nb1"] == 1),
        Atom("prev_neighbor2", "上期邻2", lambda f: f["nb2"] == 1),
        Atom("prev_tail10", "上期同尾10", lambda f: f["tail10"] == 1),
        Atom("prev_tail20", "上期同尾20", lambda f: f["tail20"] == 1),
        Atom("prev_mirror", "上期镜像", lambda f: f["mirror"] == 1),
        Atom("prev_bridge", "上期连号桥", lambda f: f["bridge"] == 1),
        Atom("prev_endpoint", "上期连号端点", lambda f: f["endpoint"] == 1),
        Atom("hot_c5_ge2", "5期热2+", lambda f: f["c5"] >= 2),
        Atom("hot_c10_ge4", "10期热4+", lambda f: f["c10"] >= 4),
        Atom("warm_c20_ge6", "20期温6+", lambda f: f["c20"] >= 6),
        Atom("cold_gap_ge10", "间隔10+", lambda f: f["gap"] >= 10),
        Atom("cold_gap_ge20", "间隔20+", lambda f: f["gap"] >= 20),
        Atom("fresh_gap_2_5", "间隔2-5", lambda f: 2 <= f["gap"] <= 5),
        Atom("not_seen_5", "近5未出", lambda f: f["c5"] == 0),
        Atom("rise_c5_vs_20", "5/20走强", lambda f: f["rise5_20"] == 1),
        Atom("drop_c5_vs_20", "5/20断档", lambda f: f["drop5_20"] == 1),
        Atom("tail_cluster_prev", "上期尾簇", lambda f: f["tail_prev_count"] >= 3),
        Atom("tail_sparse_prev", "上期尾空", lambda f: f["tail_prev_count"] == 0),
        Atom("zone_cluster_prev", "上期区段密", lambda f: f["zone_prev_count"] >= 4),
        Atom("zone_sparse_prev", "上期区段空", lambda f: f["zone_prev_count"] == 0),
        Atom("tail_hot_20", "20期尾热", lambda f: f["tail20_count"] >= TAIL20_HOT_THRESHOLD),
        Atom("tail_cold_20", "20期尾冷", lambda f: f["tail20_count"] <= TAIL20_COLD_THRESHOLD),
        Atom("zone_hot_20", "20期区热", lambda f: f["zone20_count"] >= ZONE20_HOT_THRESHOLD),
        Atom("zone_cold_20", "20期区冷", lambda f: f["zone20_count"] <= ZONE20_COLD_THRESHOLD),
        Atom("low_1_20", "低段1-20", lambda f: f["zone4"] == 0),
        Atom("mid_21_40", "中低21-40", lambda f: f["zone4"] == 1),
        Atom("mid_41_60", "中高41-60", lambda f: f["zone4"] == 2),
        Atom("high_61_80", "高段61-80", lambda f: f["zone4"] == 3),
        Atom("odd", "奇号", lambda f: f["odd"] == 1),
        Atom("even", "偶号", lambda f: f["odd"] == 0),
        Atom("tail_low", "尾0-4", lambda f: f["tail_low"] == 1),
        Atom("tail_high", "尾5-9", lambda f: f["tail_low"] == 0),
    )


def build_training_frames(draws: list[Draw], atoms: tuple[Atom, ...]) -> list[Frame]:
    start = max(MIN_HISTORY_INDEX, len(draws) - OVERFIT_WINDOW)
    return [build_frame(draws[:index], draws[index].period, atoms) for index in range(start, len(draws))]


def build_frame(history: list[Draw], period: str, atoms: tuple[Atom, ...]) -> Frame:
    if len(history) < MIN_HISTORY_INDEX:
        raise ValueError(f"history shorter than {MIN_HISTORY_INDEX} for target {period}")
    features = feature_table(history)
    atom_sets = {
        atom.name: frozenset(number for number, row in features.items() if atom.predicate(row))
        for atom in atoms
    }
    return Frame(
        index=len(history),
        period=period,
        prev_period=history[-1].period,
        previous=history[-1].numbers,
        features=features,
        atom_sets=atom_sets,
    )


def feature_table(history: list[Draw]) -> dict[int, dict[str, int]]:
    counts = {window: count_window(history, window) for window in (3, 5, 10, 20, 40)}
    previous = history[-1].numbers
    relation_sets = previous_relation_sets(previous)
    context = FeatureContext(
        history=history,
        counts=counts,
        relation_sets=relation_sets,
        previous_tail_counts=Counter(number % 10 for number in previous),
        previous_zone_counts=Counter(zone10(number) for number in previous),
        tail20_counts=tail_counts(counts[20]),
        zone20_counts=zone_counts(counts[20]),
    )
    return {
        number: number_features(number, context)
        for number in range(1, MAX_NUMBER + 1)
    }


def count_window(history: list[Draw], window: int) -> Counter[int]:
    rows = history[-window:]
    return Counter(number for draw in rows for number in draw.numbers)


def previous_relation_sets(previous: frozenset[int]) -> dict[str, frozenset[int]]:
    return {
        "nb1": relation_offsets(previous, (-1, 1)),
        "nb2": relation_offsets(previous, (-2, 2)),
        "tail10": relation_offsets(previous, (-10, 10)),
        "tail20": relation_offsets(previous, (-20, 20)),
        "mirror": frozenset(MAX_NUMBER + 1 - number for number in previous),
        "bridge": bridge_numbers(previous),
        "endpoint": endpoint_numbers(previous),
    }


def relation_offsets(numbers: frozenset[int], offsets: tuple[int, ...]) -> frozenset[int]:
    return frozenset(candidate for number in numbers for offset in offsets if in_range(candidate := number + offset))


def bridge_numbers(numbers: frozenset[int]) -> frozenset[int]:
    selected: set[int] = set()
    ordered = sorted(numbers)
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1 :]:
            gap = right - left
            if gap > 5:
                break
            if gap > 1:
                selected.update(range(left + 1, right))
    return frozenset(selected - set(numbers))


def endpoint_numbers(numbers: frozenset[int]) -> frozenset[int]:
    selected: set[int] = set()
    for run in consecutive_runs(sorted(numbers)):
        if len(run) >= 2:
            selected.update(number for number in (run[0] - 1, run[-1] + 1) if in_range(number))
    return frozenset(selected - set(numbers))


def consecutive_runs(numbers: list[int]) -> list[list[int]]:
    if not numbers:
        return []
    runs = [[numbers[0]]]
    for number in numbers[1:]:
        if number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return runs


def tail_counts(number_counts: Counter[int]) -> Counter[int]:
    return Counter({tail: sum(count for number, count in number_counts.items() if number % 10 == tail) for tail in range(10)})


def zone_counts(number_counts: Counter[int]) -> Counter[int]:
    return Counter({zone: sum(count for number, count in number_counts.items() if zone10(number) == zone) for zone in range(8)})


def number_features(number: int, context: FeatureContext) -> dict[str, int]:
    c5 = context.counts[5][number]
    c20 = context.counts[20][number]
    return {
        "prev": int(number in context.history[-1].numbers),
        "nb1": int(number in context.relation_sets["nb1"]),
        "nb2": int(number in context.relation_sets["nb2"]),
        "tail10": int(number in context.relation_sets["tail10"]),
        "tail20": int(number in context.relation_sets["tail20"]),
        "mirror": int(number in context.relation_sets["mirror"]),
        "bridge": int(number in context.relation_sets["bridge"]),
        "endpoint": int(number in context.relation_sets["endpoint"]),
        "c3": context.counts[3][number],
        "c5": c5,
        "c10": context.counts[10][number],
        "c20": c20,
        "c40": context.counts[40][number],
        "gap": gap_since_seen(number, context.history),
        "rise5_20": int(c5 * 4 > c20 + 1),
        "drop5_20": int(c5 == 0 and c20 >= 5),
        "tail_prev_count": context.previous_tail_counts[number % 10],
        "zone_prev_count": context.previous_zone_counts[zone10(number)],
        "tail20_count": context.tail20_counts[number % 10],
        "zone20_count": context.zone20_counts[zone10(number)],
        "zone4": (number - 1) // 20,
        "odd": number % 2,
        "tail_low": int(number % 10 <= 4),
    }


def gap_since_seen(number: int, history: list[Draw]) -> int:
    for gap, draw in enumerate(reversed(history), start=1):
        if number in draw.numbers:
            return gap
    return NO_RECENT_GAP


def zone10(number: int) -> int:
    return (number - 1) // 10


def search_rules(frames: list[Frame], draws: list[Draw], atoms: tuple[Atom, ...]) -> list[RuleCandidate]:
    actual_by_index = {index: draws[index].numbers for index in range(len(draws))}
    atom_labels = {atom.name: atom.label for atom in atoms}
    rows: list[RuleCandidate] = []
    for atom_count in range(1, MAX_ATOMS_PER_RULE + 1):
        for combo in itertools.combinations((atom.name for atom in atoms), atom_count):
            if not has_dynamic_atom(combo):
                continue
            metrics = evaluate_rule(combo, frames, actual_by_index)
            if metrics.active_periods >= MIN_ACTIVE_PERIODS:
                rows.append(RuleCandidate(combo, " + ".join(atom_labels[name] for name in combo), metrics))
    rows.sort(key=lambda row: (-row.metrics.score, -row.metrics.ge5, row.metrics.avg_size, row.atoms))
    return rows[:TOP_RULE_COUNT]


def has_dynamic_atom(combo: tuple[str, ...]) -> bool:
    static_atoms = {"low_1_20", "mid_21_40", "mid_41_60", "high_61_80", "odd", "even", "tail_low", "tail_high"}
    return any(atom not in static_atoms for atom in combo)


def evaluate_rule(combo: tuple[str, ...], frames: list[Frame], actual_by_index: Mapping[int, frozenset[int]]) -> RuleMetrics:
    hit_total = 0
    selected_total = 0
    active_periods = 0
    ge4 = 0
    ge5 = 0
    for frame in frames:
        selected = selected_for_combo(frame, combo)
        if not MIN_RULE_POOL_SIZE <= len(selected) <= MAX_RULE_POOL_SIZE:
            continue
        hits = len(selected & actual_by_index[frame.index])
        active_periods += 1
        selected_total += len(selected)
        hit_total += hits
        ge4 += int(hits >= 4)
        ge5 += int(hits >= 5)
    return metrics_from_counts(active_periods, selected_total, hit_total, ge4, ge5, len(frames))


def selected_for_combo(frame: Frame, combo: tuple[str, ...]) -> frozenset[int]:
    sets = [frame.atom_sets[name] for name in combo]
    if not sets:
        return frozenset()
    return frozenset(set.intersection(*(set(row) for row in sets)))


def metrics_from_counts(
    active_periods: int,
    selected_total: int,
    hit_total: int,
    ge4: int,
    ge5: int,
    frame_count: int,
) -> RuleMetrics:
    if active_periods == 0 or selected_total == 0:
        return RuleMetrics(0, 0.0, 0.0, 0.0, 0.0, ge4, ge5, 0.0)
    avg_size = selected_total / active_periods
    avg_hits = hit_total / active_periods
    expected = avg_size * DRAW_SIZE / MAX_NUMBER
    lift = avg_hits / expected if expected else 0.0
    precision = hit_total / selected_total
    lift_bonus = max(lift - 1.0, 0.0)
    size_penalty = abs(avg_size - TARGET_RULE_POOL_SIZE) * SCORE_SIZE_PENALTY
    score = round(
        ge5 * SCORE_GE5_WEIGHT
        + ge4 * SCORE_GE4_WEIGHT
        + avg_hits * SCORE_AVG_HIT_WEIGHT
        + lift_bonus * SCORE_LIFT_WEIGHT
        + active_periods / frame_count * SCORE_ACTIVE_WEIGHT
        - size_penalty,
        6,
    )
    return RuleMetrics(active_periods, avg_size, avg_hits, precision, lift, ge4, ge5, score)


def build_current_universe(daily: Mapping[str, object]) -> Universe:
    line_pools = tuple(extract_line_pools(daily))
    anchors = tuple(anchor_rows(line_pools))
    derived = tuple(derived_rows(anchors[:ANCHOR_POOL_SIZE]))
    numbers = unique_numbers([row["number"] for row in anchors[:ANCHOR_POOL_SIZE]] + [row["number"] for row in derived[:DERIVED_UNIVERSE_LIMIT]])
    return Universe(line_pools=line_pools, anchors=anchors, derived=derived, numbers=frozenset(numbers))


def extract_line_pools(daily: Mapping[str, object]) -> list[dict]:
    rows: list[dict] = []
    for line in daily.get("three_lines", []):
        if isinstance(line, Mapping):
            rows.append({"key": str(line.get("key")), "pool12": require_pool(line, "pool12")})
    for line in daily.get("experiment_lines", []):
        if isinstance(line, Mapping) and line.get("source") == "residual_attention":
            ticket = line.get("ticket")
            if isinstance(ticket, Mapping):
                rows.append({"key": "residual", "pool12": require_pool(ticket, "pool12")})
    if len(rows) < 4:
        raise ValueError(f"expected at least 4 daily line pools, got {len(rows)}")
    return rows


def require_pool(row: Mapping[str, object], key: str) -> tuple[int, ...]:
    values = row.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"missing daily {key}")
    numbers = tuple(int(value) for value in values)
    if any(not in_range(number) for number in numbers):
        raise ValueError(f"invalid daily {key}: {values}")
    return numbers


def anchor_rows(line_pools: tuple[dict, ...]) -> list[dict]:
    counts: Counter[int] = Counter()
    ranks: defaultdict[int, float] = defaultdict(float)
    sources: defaultdict[int, list[str]] = defaultdict(list)
    first_seen: dict[int, int] = {}
    for line in line_pools:
        for rank, number in enumerate(line["pool12"], start=1):
            first_seen.setdefault(number, len(first_seen))
            counts[number] += 1
            ranks[number] += max(13 - rank, 0)
            sources[number].append(str(line["key"]))
    rows = [
        {"number": number, "count": counts[number], "score": counts[number] * 10.0 + ranks[number], "sources": sources[number]}
        for number in counts
    ]
    rows.sort(key=lambda row: (-row["score"], first_seen[row["number"]], row["number"]))
    return rows


def derived_rows(anchors: tuple[dict, ...]) -> list[dict]:
    original = {row["number"] for row in anchors}
    events: defaultdict[int, list[str]] = defaultdict(list)
    for row in anchors:
        for source, offsets, _weight in STAGE140_SOURCE_RULES:
            for offset in offsets:
                number = MAX_NUMBER + 1 - row["number"] if source == "mirror" else row["number"] + offset
                if in_range(number) and number not in original:
                    events[number].append(source)
    add_bridge_events(events, original)
    add_endpoint_events(events, original)
    rows = [{"number": number, "sources": sorted(set(sources)), "source_count": len(set(sources))} for number, sources in events.items()]
    rows.sort(key=lambda row: (-row["source_count"], row["number"]))
    return rows


def add_bridge_events(events: defaultdict[int, list[str]], original: set[int]) -> None:
    ordered = sorted(original)
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1 :]:
            gap = right - left
            if gap > 5:
                break
            for number in range(left + 1, right):
                if number not in original:
                    events[number].append("bridge")


def add_endpoint_events(events: defaultdict[int, list[str]], original: set[int]) -> None:
    for run in consecutive_runs(sorted(original)):
        if len(run) >= 2:
            for number in (run[0] - 1, run[-1] + 1):
                if in_range(number) and number not in original:
                    events[number].append("endpoint")


def current_rule_rows(rules: list[RuleCandidate], frame: Frame) -> list[dict]:
    rows: list[dict] = []
    for index, rule in enumerate(rules, start=1):
        selected = sorted(selected_for_combo(frame, rule.atoms), key=lambda number: human_order_key(frame, number))
        rows.append({"rank": index, "atoms": rule.atoms, "label": rule.label, "selected": selected, "metrics": metrics_payload(rule.metrics)})
    return rows


def human_order_key(frame: Frame, number: int) -> tuple[int, int]:
    feature = frame.features[number]
    priority = (
        "nb1",
        "nb2",
        "tail10",
        "prev",
        "endpoint",
        "bridge",
        "tail20",
        "mirror",
    )
    for index, key in enumerate(priority):
        if feature[key] == 1:
            return (index, number)
    return (len(priority), number)


def output_pool(rows: list[dict], universe: Universe) -> list[int]:
    selected: list[int] = []
    for row in rows:
        accepted_from_card = 0
        for number in row["selected"]:
            if number in universe.numbers and number not in selected:
                selected.append(number)
                accepted_from_card += 1
            if accepted_from_card >= RULE_CARD_QUOTA:
                break
    if len(selected) < MIN_DIRECT_POOL_SIZE:
        raise ValueError(f"overfit accepted pool has {len(selected)} numbers; no ticket generated")
    return selected[:OUTPUT_POOL_SIZE]


def ticket_payload(pool: list[int]) -> dict:
    direct = pool[:DIRECT_TICKET_SIZE]
    return {
        "direct6": direct,
        "cover": {f"budget{budget}": greedy_cover(pool, budget) for budget in COVER_BUDGETS},
    }


def greedy_cover(pool: list[int], budget: int) -> list[list[int]]:
    combos = [tuple(combo) for combo in itertools.combinations(pool, DIRECT_TICKET_SIZE)]
    covered: set[tuple[int, int]] = set()
    selected: list[tuple[int, ...]] = []
    while combos and len(selected) < budget:
        combo = max(combos, key=lambda item: (new_pair_count(item, covered), -sum(item)))
        selected.append(combo)
        covered.update(itertools.combinations(combo, 2))
        combos.remove(combo)
    return [list(combo) for combo in selected]


def new_pair_count(combo: tuple[int, ...], covered: set[tuple[int, int]]) -> int:
    return sum(1 for pair in itertools.combinations(combo, 2) if pair not in covered)


def build_payload(inputs: PayloadInputs) -> dict:
    target = inputs.daily["target"]
    return {
        "stage": "stage144_rolling_overfit_rule_refresh",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "latest_settled": draw_payload(inputs.draws[-1]),
        "target": target,
        "contract": "update history first, refit overfit rule cards, then emit next-period pool",
        "status": "overfit_research_next_only",
        "input_report": str(DAILY_PATH.relative_to(ROOT)),
        "input_history": str(HISTORY_PATH.relative_to(ROOT)),
        "config": config_payload(),
        "atoms": [{"name": atom.name, "label": atom.label} for atom in inputs.atoms],
        "top_rules": rule_payloads(inputs.rules),
        "current_rule_fire": inputs.current_rows,
        "current_universe": universe_payload(inputs.universe),
        "outputs": {"pool12": inputs.pool, **inputs.tickets},
        "in_sample_overfit": ensemble_metrics(inputs.rules, inputs.draws, inputs.atoms),
    }


def config_payload() -> dict:
    return {
        "overfit_window": OVERFIT_WINDOW,
        "top_rule_count": TOP_RULE_COUNT,
        "rule_atom_depth": MAX_ATOMS_PER_RULE,
        "rule_pool_bounds": [MIN_RULE_POOL_SIZE, MAX_RULE_POOL_SIZE],
        "multi_objective": {
            "ge5": SCORE_GE5_WEIGHT,
            "ge4": SCORE_GE4_WEIGHT,
            "avg_hits": SCORE_AVG_HIT_WEIGHT,
            "lift": SCORE_LIFT_WEIGHT,
            "active_ratio": SCORE_ACTIVE_WEIGHT,
            "size_penalty": SCORE_SIZE_PENALTY,
        },
        "candidate_universe": "Stage140 daily anchors + generated neighbor/tail/mirror/bridge/endpoint supplements",
    }


def draw_payload(draw: Draw) -> dict:
    return {"period": draw.period, "date": draw.date, "numbers": sorted(draw.numbers)}


def rule_payloads(rules: list[RuleCandidate]) -> list[dict]:
    return [
        {"rank": index, "atoms": rule.atoms, "label": rule.label, "metrics": metrics_payload(rule.metrics)}
        for index, rule in enumerate(rules, start=1)
    ]


def metrics_payload(metrics: RuleMetrics) -> dict:
    return {
        "active_periods": metrics.active_periods,
        "avg_size": round(metrics.avg_size, 4),
        "avg_hits": round(metrics.avg_hits, 4),
        "precision": round(metrics.precision, 6),
        "lift": round(metrics.lift, 4),
        "ge4": metrics.ge4,
        "ge5": metrics.ge5,
        "score": metrics.score,
    }


def universe_payload(universe: Universe) -> dict:
    return {
        "line_pools": list(universe.line_pools),
        "anchors": list(universe.anchors[:20]),
        "derived": list(universe.derived[:DERIVED_UNIVERSE_LIMIT]),
        "numbers": sorted(universe.numbers),
    }


def ensemble_metrics(rules: list[RuleCandidate], draws: list[Draw], atoms: tuple[Atom, ...]) -> dict:
    start = max(MIN_HISTORY_INDEX, len(draws) - OVERFIT_WINDOW)
    rows = []
    for index in range(start, len(draws)):
        frame = build_frame(draws[:index], draws[index].period, atoms)
        pool = ensemble_pool_for_frame(rules, frame)
        hits = sorted(set(pool) & draws[index].numbers)
        rows.append({"period": draws[index].period, "pool": pool, "hits": hits, "hit_count": len(hits)})
    return aggregate_ensemble_rows(rows)


def ensemble_pool_for_frame(rules: list[RuleCandidate], frame: Frame) -> list[int]:
    selected: list[int] = []
    for rule in rules:
        numbers = sorted(selected_for_combo(frame, rule.atoms), key=lambda number: human_order_key(frame, number))
        for number in numbers:
            if number not in selected:
                selected.append(number)
            if len(selected) >= OUTPUT_POOL_SIZE:
                return selected
    return selected


def aggregate_ensemble_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("ensemble rows are empty")
    hit_counts = [int(row["hit_count"]) for row in rows]
    return {
        "periods": len(rows),
        "avg_hits": round(sum(hit_counts) / len(hit_counts), 4),
        "ge4": sum(1 for value in hit_counts if value >= 4),
        "ge5": sum(1 for value in hit_counts if value >= 5),
        "last20": rows[-20:],
    }


def unique_numbers(numbers: list[int]) -> list[int]:
    selected: list[int] = []
    for number in numbers:
        if number not in selected:
            selected.append(number)
    return selected


def in_range(number: int) -> bool:
    return 1 <= number <= MAX_NUMBER


if __name__ == "__main__":
    main()
