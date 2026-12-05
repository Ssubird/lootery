"""Stage140: deterministic forward rule pipeline from latent rule forensics."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
RESULT_PATH = DIR / "forward_rule_pipeline.json"
SUMMARY_PATH = DIR / "summary.md"

POOL_SIZE = 12
MAX_NUMBER = 80
DRAW_COUNT = 20
RANK_POINTS_BASE = 13
COUNT_WEIGHT = 10.0
CONFLUENCE_STEP = 0.18

COMPARISON_DRAWS = {
    "2026154": {
        "date": "2026-06-13",
        "numbers": [7, 10, 12, 13, 17, 18, 26, 29, 33, 38, 41, 47, 50, 54, 56, 57, 58, 62, 68, 73],
    }
}


@dataclass(frozen=True)
class SourceRule:
    name: str
    offsets: tuple[int, ...]
    weight: float


@dataclass(frozen=True)
class LinePool:
    key: str
    numbers: tuple[int, ...]


@dataclass(frozen=True)
class AnchorScore:
    number: int
    count: int
    rank_score: float
    score: float
    first_seen: int
    sources: tuple[str, ...]


@dataclass(frozen=True)
class SourceEvent:
    number: int
    source: str
    value: float


@dataclass(frozen=True)
class CandidateScore:
    number: int
    final_score: float
    base_score: float
    prior: float
    sources: tuple[str, ...]
    source_scores: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class PickView:
    name: str
    numbers: tuple[int, ...]
    rationale: str


@dataclass(frozen=True)
class PipelineArtifacts:
    report: dict
    line_pools: tuple[LinePool, ...]
    anchors: tuple[AnchorScore, ...]
    candidates: tuple[CandidateScore, ...]
    views: tuple[PickView, ...]


SOURCE_RULES = (
    SourceRule("neighbor2", (-2, 2), 1.22),
    SourceRule("tail10", (-10, 10), 1.12),
    SourceRule("tail20", (-20, 20), 1.08),
    SourceRule("neighbor1", (-1, 1), 1.02),
    SourceRule("mirror", (0,), 0.82),
)


def main() -> None:
    report = read_json(REPORT_PATH)
    line_pools = tuple(extract_line_pools(report))
    anchors = tuple(build_anchor_scores(line_pools))
    base_anchors = anchors[:POOL_SIZE]
    candidates = tuple(build_candidate_scores(base_anchors))
    views = tuple(build_pick_views(base_anchors, candidates))
    payload = build_payload(PipelineArtifacts(report, line_pools, anchors, candidates, views))
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def extract_line_pools(report: dict) -> list[LinePool]:
    line_pools: list[LinePool] = []
    for row in report.get("three_lines", []):
        numbers = require_numbers(row, "pool12")
        line_pools.append(LinePool(key=str(row["key"]), numbers=tuple(numbers)))
    for row in report.get("experiment_lines", []):
        if row.get("source") != "residual_attention":
            continue
        ticket = row.get("ticket")
        if not isinstance(ticket, dict):
            raise ValueError("residual_attention ticket is missing")
        numbers = require_numbers(ticket, "pool12")
        line_pools.append(LinePool(key="residual", numbers=tuple(numbers)))
    if len(line_pools) < 4:
        raise ValueError(f"expected at least 4 line pools, got {len(line_pools)}")
    return line_pools


def require_numbers(row: dict, key: str) -> list[int]:
    values = row.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"missing non-empty {key}")
    numbers = [int(value) for value in values]
    invalid = [number for number in numbers if not in_range(number)]
    if invalid:
        raise ValueError(f"invalid numbers in {key}: {invalid}")
    return numbers


def in_range(number: int) -> bool:
    return 1 <= number <= MAX_NUMBER


def build_anchor_scores(line_pools: tuple[LinePool, ...]) -> list[AnchorScore]:
    counts: Counter[int] = Counter()
    rank_scores: defaultdict[int, float] = defaultdict(float)
    sources: defaultdict[int, list[str]] = defaultdict(list)
    first_seen: dict[int, int] = {}
    seen_index = 0
    for line in line_pools:
        for rank, number in enumerate(line.numbers, start=1):
            if number not in first_seen:
                first_seen[number] = seen_index
                seen_index += 1
            counts[number] += 1
            rank_scores[number] += max(RANK_POINTS_BASE - rank, 0)
            sources[number].append(line.key)
    rows = [
        AnchorScore(
            number=number,
            count=counts[number],
            rank_score=rank_scores[number],
            score=counts[number] * COUNT_WEIGHT + rank_scores[number],
            first_seen=first_seen[number],
            sources=tuple(sources[number]),
        )
        for number in counts
    ]
    rows.sort(key=lambda row: (-row.score, row.first_seen, row.number))
    return rows


def build_candidate_scores(anchors: tuple[AnchorScore, ...]) -> list[CandidateScore]:
    anchor_by_number = {anchor.number: anchor for anchor in anchors}
    original_numbers = set(anchor_by_number)
    events = source_rule_events(anchors, original_numbers)
    events.extend(bridge_events(anchor_by_number, original_numbers))
    events.extend(endpoint_events(anchor_by_number, original_numbers))
    grouped: defaultdict[int, list[SourceEvent]] = defaultdict(list)
    for event in events:
        grouped[event.number].append(event)
    rows = [candidate_from_events(number, grouped[number]) for number in grouped]
    rows.sort(key=lambda row: (-row.final_score, row.number))
    return rows


def source_rule_events(anchors: tuple[AnchorScore, ...], original_numbers: set[int]) -> list[SourceEvent]:
    events: list[SourceEvent] = []
    for anchor in anchors:
        for rule in SOURCE_RULES:
            for offset in rule.offsets:
                number = mirror_number(anchor.number) if rule.name == "mirror" else anchor.number + offset
                if in_range(number) and number not in original_numbers:
                    events.append(SourceEvent(number, rule.name, anchor.score * rule.weight))
    return events


def mirror_number(number: int) -> int:
    return MAX_NUMBER + 1 - number


def bridge_events(anchor_by_number: dict[int, AnchorScore], original_numbers: set[int]) -> list[SourceEvent]:
    events: list[SourceEvent] = []
    numbers = sorted(original_numbers)
    for left_index, left in enumerate(numbers):
        for right in numbers[left_index + 1 :]:
            gap = right - left
            if gap > 5:
                break
            if gap <= 1:
                continue
            value = (anchor_by_number[left].score + anchor_by_number[right].score) / gap * 0.72
            for number in range(left + 1, right):
                if number not in original_numbers:
                    events.append(SourceEvent(number, "bridge", value))
    return events


def endpoint_events(anchor_by_number: dict[int, AnchorScore], original_numbers: set[int]) -> list[SourceEvent]:
    events: list[SourceEvent] = []
    for run in consecutive_runs(sorted(original_numbers)):
        if len(run) < 2:
            continue
        average_score = sum(anchor_by_number[number].score for number in run) / len(run)
        for number in (run[0] - 1, run[-1] + 1):
            if in_range(number) and number not in original_numbers:
                events.append(SourceEvent(number, "endpoint", average_score * 0.60))
    return events


def consecutive_runs(numbers: list[int]) -> list[list[int]]:
    if not numbers:
        return []
    runs = [[numbers[0]]]
    for number in numbers[1:]:
        if number == runs[-1][-1] + 1:
            runs[-1].append(number)
            continue
        runs.append([number])
    return runs


def candidate_from_events(number: int, events: list[SourceEvent]) -> CandidateScore:
    source_scores: defaultdict[str, float] = defaultdict(float)
    for event in events:
        source_scores[event.source] += event.value
    base_score = sum(source_scores.values())
    sources = tuple(sorted(source_scores, key=lambda name: (-source_scores[name], name)))
    prior = number_prior(number)
    multiplier = 1 + CONFLUENCE_STEP * (len(sources) - 1)
    final_score = base_score * multiplier + prior
    return CandidateScore(
        number=number,
        final_score=round(final_score, 6),
        base_score=round(base_score, 6),
        prior=round(prior, 6),
        sources=sources,
        source_scores=tuple((name, round(source_scores[name], 6)) for name in sources),
    )


def number_prior(number: int) -> float:
    tail = number % 10
    zone = (number - 1) // 20
    return -0.35 * (number / MAX_NUMBER) - 0.25 * (tail / 9) - 0.2 * (zone / 3) - 0.1 * (number % 2)


def build_pick_views(anchors: tuple[AnchorScore, ...], candidates: tuple[CandidateScore, ...]) -> list[PickView]:
    consensus = seed_only_extreme_consensus(anchors)
    state_originals = data_residual_state_originals(anchors)
    supplements = tuple(candidate.number for candidate in candidates)
    compact_originals = consensus[:2]
    expanded_originals = unique_numbers(compact_originals + state_originals[:2])
    return [
        PickView("original_pool12", tuple(anchor.number for anchor in anchors[:12]), "four-line count/rank seed pool"),
        PickView("rule_pool12", unique_numbers(compact_originals + supplements[:10]), "2 consensus originals + top 10 derived supplements"),
        PickView("rule_pool16", unique_numbers(expanded_originals + supplements[:12]), "consensus originals + data/residual originals + top supplements"),
        PickView("balanced6", unique_numbers(compact_originals + state_originals[:1] + supplements[:3]), "xuan5/fushi6 compact balanced view"),
        PickView("supplement_probe6", supplements[:6], "pure derived-source probe"),
        PickView("source_quota6", source_quota_ticket(candidates), "one representative from high-value derived families"),
    ]


def seed_only_extreme_consensus(anchors: tuple[AnchorScore, ...]) -> tuple[int, ...]:
    selected: list[int] = []
    for anchor in anchors:
        is_seed_only = anchor.count >= 4
        if is_seed_only:
            continue
        selected.append(anchor.number)
    return tuple(selected)


def data_residual_state_originals(anchors: tuple[AnchorScore, ...]) -> tuple[int, ...]:
    selected = [
        anchor.number
        for anchor in anchors
        if "data" in anchor.sources and "residual" in anchor.sources and anchor.count <= 3
    ]
    return tuple(selected)


def source_quota_ticket(candidates: tuple[CandidateScore, ...]) -> tuple[int, ...]:
    priority = ("neighbor2", "mirror", "tail10", "endpoint", "neighbor1", "bridge")
    selected: list[int] = []
    for source in priority:
        for candidate in candidates:
            if source in candidate.sources and candidate.number not in selected:
                selected.append(candidate.number)
                break
    return tuple(selected)


def unique_numbers(numbers: tuple[int, ...]) -> tuple[int, ...]:
    selected: list[int] = []
    for number in numbers:
        if number not in selected:
            selected.append(number)
    return tuple(selected)


def build_payload(artifacts: PipelineArtifacts) -> dict:
    target = artifacts.report["target"]
    comparison = comparison_payload(str(target["period"]), list(artifacts.views))
    return {
        "stage": "stage140_forward_rule_pipeline",
        "status": "research_only_single_draw_replay",
        "production_allowed": False,
        "production_block_reason": "single settled draw replay is not evidence of a predictive edge",
        "input_report": str(REPORT_PATH.relative_to(ROOT)),
        "target": target,
        "rulebook": rulebook_payload(),
        "line_pools": [line_pool_payload(row) for row in artifacts.line_pools],
        "anchor_pool": [anchor_payload(row) for row in artifacts.anchors[:20]],
        "derived_candidates": [candidate_payload(row) for row in artifacts.candidates[:30]],
        "outputs": [view_payload(row) for row in artifacts.views],
        "comparison": comparison,
        "evidence": evidence_payload(comparison),
    }


def rulebook_payload() -> dict:
    return {
        "anchor_score": "count * 10 + sum(13 - rank)",
        "seed_only_rule": "numbers appearing in all four lines can seed derived candidates but do not consume direct slots",
        "state_original_rule": "data-line and residual-line agreement supplies extra original direct slots",
        "derived_sources": [
            {"source": rule.name, "offsets": rule.offsets, "weight": rule.weight}
            for rule in SOURCE_RULES
        ],
        "extra_sources": [
            {"source": "bridge", "rule": "fill gaps <= 5 between original anchors"},
            {"source": "endpoint", "rule": "extend consecutive original-anchor runs by one"},
        ],
        "candidate_score": "base * (1 + 0.18 * (unique_sources - 1)) + low-number prior",
    }


def line_pool_payload(row: LinePool) -> dict:
    return {"key": row.key, "pool12": format_numbers(row.numbers)}


def anchor_payload(row: AnchorScore) -> dict:
    return {
        "number": row.number,
        "score": round(row.score, 6),
        "count": row.count,
        "rank_score": round(row.rank_score, 6),
        "sources": list(row.sources),
    }


def candidate_payload(row: CandidateScore) -> dict:
    return {
        "number": row.number,
        "score": row.final_score,
        "base_score": row.base_score,
        "prior": row.prior,
        "sources": list(row.sources),
        "source_scores": dict(row.source_scores),
    }


def view_payload(row: PickView) -> dict:
    return {"name": row.name, "numbers": format_numbers(row.numbers), "rationale": row.rationale}


def comparison_payload(period: str, views: list[PickView]) -> dict:
    if period not in COMPARISON_DRAWS:
        return {"status": "not_configured", "period": period}
    draw = COMPARISON_DRAWS[period]
    draw_numbers = tuple(int(number) for number in draw["numbers"])
    return {
        "status": "settled_draw_configured",
        "period": period,
        "date": draw["date"],
        "draw": format_numbers(draw_numbers),
        "outputs": [hit_payload(view, draw_numbers) for view in views],
        "previous_references": previous_reference_payloads(draw_numbers),
    }


def hit_payload(view: PickView, draw_numbers: tuple[int, ...]) -> dict:
    hits = tuple(number for number in view.numbers if number in set(draw_numbers))
    size = len(view.numbers)
    hit_count = len(hits)
    return {
        "name": view.name,
        "size": size,
        "hits": format_numbers(hits),
        "hit_count": hit_count,
        "expected_random_hits": expected_random_hits(size),
        "random_p_ge_hits": random_pool_tail_probability(size, hit_count),
        "evidence_status": single_draw_status(size, hit_count),
    }


def previous_reference_payloads(draw_numbers: tuple[int, ...]) -> list[dict]:
    references = (
        ("daily_main_xuan5", (2, 12, 14, 27, 53)),
        ("daily_variant_xuan5", (2, 7, 12, 38, 77)),
        ("latent8_state_consensus6", (27, 53, 55, 11, 14, 54)),
        ("latent8_best_knn6", (7, 48, 55, 57, 27, 68)),
    )
    return [reference_payload(name, numbers, draw_numbers) for name, numbers in references]


def reference_payload(name: str, numbers: tuple[int, ...], draw_numbers: tuple[int, ...]) -> dict:
    hits = tuple(number for number in numbers if number in set(draw_numbers))
    size = len(numbers)
    hit_count = len(hits)
    return {
        "name": name,
        "numbers": format_numbers(numbers),
        "size": size,
        "hits": format_numbers(hits),
        "hit_count": hit_count,
        "expected_random_hits": expected_random_hits(size),
        "random_p_ge_hits": random_pool_tail_probability(size, hit_count),
        "evidence_status": single_draw_status(size, hit_count),
    }


def evidence_payload(comparison: dict) -> dict:
    if comparison["status"] != "settled_draw_configured":
        return {"verdict": "pending_no_settled_draw", "production_allowed": False}
    return {
        "verdict": "single_draw_replay_only",
        "production_allowed": False,
        "reason": "n=1 settled draw cannot validate a rule; use as diagnostics only",
        "baseline": "Hypergeometric(N=80, K=20, n=pool_size)",
        "interpretation": "P>=hits is the chance a random pool of the same size hits at least this many.",
    }


def expected_random_hits(pool_size: int) -> float:
    return round(pool_size * DRAW_COUNT / MAX_NUMBER, 6)


def random_pool_tail_probability(pool_size: int, hit_count: int) -> float:
    upper = min(pool_size, DRAW_COUNT)
    total = math.comb(MAX_NUMBER, pool_size)
    tail = sum(hypergeom_count(pool_size, hits) for hits in range(hit_count, upper + 1))
    return round(tail / total, 6)


def hypergeom_count(pool_size: int, hits: int) -> int:
    misses = pool_size - hits
    if hits < 0 or misses < 0 or hits > DRAW_COUNT or misses > MAX_NUMBER - DRAW_COUNT:
        return 0
    return math.comb(DRAW_COUNT, hits) * math.comb(MAX_NUMBER - DRAW_COUNT, misses)


def single_draw_status(pool_size: int, hit_count: int) -> str:
    p_value = random_pool_tail_probability(pool_size, hit_count)
    if p_value <= 0.01:
        return "single_draw_extreme_not_validated"
    if p_value <= 0.05:
        return "single_draw_interesting_not_validated"
    return "within_random_noise"


def format_numbers(numbers: tuple[int, ...]) -> list[str]:
    return [f"{number:02d}" for number in numbers]


def build_summary(payload: dict) -> str:
    target = payload["target"]
    lines = [
        "# Stage140 - Forward Rule Pipeline",
        "",
        f"Target: {target['period']} / {target['date']}",
        "",
        "## Rulebook",
        "",
    ]
    lines.extend(rulebook_lines(payload["rulebook"]))
    lines.extend(["", "## Evidence Guard", ""])
    lines.extend(evidence_lines(payload["evidence"]))
    lines.extend(["", "## Outputs", ""])
    lines.extend(output_table(payload["outputs"]))
    lines.extend(["", "## Comparison", ""])
    lines.extend(comparison_lines(payload["comparison"]))
    lines.extend(["", "## Top Derived Candidates", ""])
    lines.extend(candidate_table(payload["derived_candidates"][:16]))
    lines.append("")
    return "\n".join(lines)


def rulebook_lines(rulebook: dict) -> list[str]:
    return [
        f"- anchor: {rulebook['anchor_score']}",
        f"- seed-only: {rulebook['seed_only_rule']}",
        f"- state original: {rulebook['state_original_rule']}",
        f"- candidate: {rulebook['candidate_score']}",
    ]


def evidence_lines(evidence: dict) -> list[str]:
    return [
        f"- verdict: {evidence['verdict']}",
        f"- production_allowed: {evidence['production_allowed']}",
        f"- reason: {evidence.get('reason', 'settled draw is not configured')}",
        f"- baseline: {evidence.get('baseline', 'pending')}",
    ]


def output_table(outputs: list[dict]) -> list[str]:
    rows = ["| view | numbers |", "|---|---|"]
    for row in outputs:
        rows.append(f"| {row['name']} | {' '.join(row['numbers'])} |")
    return rows


def comparison_lines(comparison: dict) -> list[str]:
    if comparison["status"] != "settled_draw_configured":
        return [f"No settled draw configured for {comparison['period']}."]
    rows = [
        f"Draw: {' '.join(comparison['draw'])}",
        "",
        "| view | size | hits | hit count | random E | P(random >= hits) | status |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in comparison["outputs"]:
        rows.append(comparison_row(row))
    rows.extend([
        "",
        "Previous references:",
        "",
        "| view | size | hits | hit count | random E | P(random >= hits) | status |",
        "|---|---:|---|---:|---:|---:|---|",
    ])
    for row in comparison["previous_references"]:
        rows.append(comparison_row(row))
    return rows


def comparison_row(row: dict) -> str:
    return (
        f"| {row['name']} | {row['size']} | {' '.join(row['hits'])} | {row['hit_count']} | "
        f"{row['expected_random_hits']:.2f} | {row['random_p_ge_hits']:.3f} | {row['evidence_status']} |"
    )


def candidate_table(candidates: list[dict]) -> list[str]:
    rows = ["| number | score | sources |", "|---:|---:|---|"]
    for row in candidates:
        rows.append(f"| {row['number']:02d} | {row['score']:.3f} | {', '.join(row['sources'])} |")
    return rows


if __name__ == "__main__":
    main()
