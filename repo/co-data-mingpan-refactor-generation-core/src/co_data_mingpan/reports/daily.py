"""Daily JSON and Markdown report writer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.data.periods import PeriodIndex
from co_data_mingpan.evaluation.calibration_gate import gate_by_calibration
from co_data_mingpan.evaluation.evidence_gate import PromotionStatus
from co_data_mingpan.evaluation.regime_policy import estimate_regime
from co_data_mingpan.prediction.meta_selector import select
from co_data_mingpan.prediction.user_rule import cold_ranking, describe_split, select_user_rule
from co_data_mingpan.prediction.adaptive_allocation import allocate
from co_data_mingpan.prediction.kill_model import select_kill
from co_data_mingpan.sources import native
from co_data_mingpan.evaluation.bet_structures import fushi_payout, fushi_stats, independent_stats
from co_data_mingpan.evaluation.keno8_math import (
    OFFICIAL_PRIZES,
    hit_probabilities,
    return_to_player,
)
from co_data_mingpan.fusion.archive_three_line import ArchivedThreeLineReport, load_archived_three_lines
from co_data_mingpan.fusion.residual_attention import ResidualResult, build_residual
from co_data_mingpan.fusion.three_lines import LineResult, build_three_lines, data_scope, target_block
from co_data_mingpan.sources.source_set import SourceSet


ARCHIVE_FALLBACK_MAX_LAG_PERIODS = 7
OOS_EDGE_REPORT = "reports/stage74_main_arch_stationarity/summary.json"


@dataclass(frozen=True)
class ThreeLineSelection:
    lines: tuple[LineResult, ...]
    source: str
    reason: str | None
    archive_lag_periods: int | None


def build_daily_report(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    archived = None
    if config.three_lines.mode == "archive" or config.paths.archive_three_line_report is not None:
        try:
            archived = load_archived_three_lines(config.paths.archive_three_line_report)
        except FileNotFoundError:
            if config.three_lines.mode == "archive":
                raise
    native_lines = tuple(build_three_lines(config, sources))
    selection = select_three_lines(
        archived,
        native_lines,
        history_latest_period(config),
        mode=config.three_lines.mode,
        period_index=history_period_index(config),
    )
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target": dict(target_block(config)),
        "data_scope": data_scope(config),
        "three_line_scope": dict(archived.scope) if archived else {},
        "three_lines_source": selection.source,
        "three_lines_fallback_reason": selection.reason,
        "three_lines_archive_lag_periods": selection.archive_lag_periods,
        "three_lines": [line_payload(line) for line in selection.lines],
        "experiment_lines": [residual_payload(build_residual(config, sources))],
        "decision_gate": daily_decision_gate(selection.lines, config, target_period=str(target_block(config)["period"])),
        "source_summary": source_summary(sources),
        "main_arch_oos_edge": load_main_arch_oos_edge(config),
        "regime": regime_block(config),
        "integrated_selection": integrated_selection_block(config, sources),
        "user_rule_selection": user_rule_selection_block(config, sources),
        "adaptive_selection": adaptive_selection_block(config, sources),
        "purchase_menu": purchase_menu_block(),
        "purchase_plan": purchase_plan_block(config, sources),
        "kill_selection": kill_selection_block(config, sources),
    }


KILL_COUNT = 6


def kill_selection_block(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    """The exclusion (杀号) list, carried together with its measured reliability.

    Killing is shipped because it is the right tool for *cost control*: dropping
    numbers from a shortlist is cheaper than buying them. It is not an accuracy claim
    -- over 1 809 periods every kill rule excluded numbers that then hit at exactly
    chance, so ``reliability.verdict`` reads ``no_measurable_kill_edge`` and travels
    with the list rather than being buried in a report.
    """
    try:
        current = {source.name: source for source in sources.current}
        fusion_source = current.get("fusion_line")
        if fusion_source is None:
            return {"numbers": [], "reason": "fusion_line is not available"}
        pool = tuple(fusion_source.ranked_numbers)[:16]
        draws = [
            tuple(sorted(int(n) for n in source.actual_numbers))
            for source in sources.historical
            if source.name == "fusion_line"
        ]
        decision = select_kill(draws, pool=list(pool), kill=KILL_COUNT, kill_only_in_pool=True)
        killed = set(decision.numbers)
        survivors = [number for number in pool if number not in killed]
        payload = decision.as_dict()
        payload["pool"] = list(pool)
        payload["survivors"] = survivors
        payload["period"] = str(fusion_source.period)
        payload["survivor_note"] = (
            f"杀完剩 {len(survivors)} 个号，命中数恰好等于宽度的隐含值 "
            f"({len(survivors) * 20 / 80:.2f})，实测 |z| < 0.7。杀号省成本，不提高准确率。"
        )
        return payload
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {"numbers": [], "reason": f"kill selection unavailable: {type(exc).__name__}: {exc}"}


# Recommended structure: six independent 选五 tickets, because the operator's current
# 6-number 复式 concentrates its payout into the all-six jackpot, which arrives about
# 0.13 times per 1000 periods. That leaves 51.08% of stake reachable versus 57.53% for
# independent tickets -- a 6.45pp difference in what actually comes back, for the same
# 12 yuan and the same play type.
PURCHASE_PLAN_TICKETS = 6
PURCHASE_PLAN_PLAY = 5


def purchase_plan_block(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    """The tickets to buy this period, in both the current and the recommended shape.

    Showing both makes the difference concrete rather than statistical: the same 12
    yuan becomes either 6 overlapping 5-subsets of 6 numbers, or 6 unrelated
    5-number tickets taken from the 30-number ranking.
    """
    try:
        current = {source.name: source for source in sources.current}
        fusion_source = current.get("fusion_line")
        if fusion_source is None:
            return {"mode": "abstain", "reason": "fusion_line is not available"}

        fusion_ranking = tuple(fusion_source.ranked_numbers)
        residual_ranking = tuple(native.ranked_numbers(native.residual_attention_scores(_scores_of(fusion_source))))
        draws = [
            tuple(sorted(int(n) for n in source.actual_numbers))
            for source in sources.historical
            if source.name == "fusion_line"
        ]
        six = select_user_rule(
            fusion_ranking=fusion_ranking,
            residual_ranking=residual_ranking,
            history=draws,
            total=USER_RULE_TOTAL,
            split=USER_RULE_SPLIT,
        )

        # current shape: every 5-subset of the six chosen numbers
        fushi_tickets = [
            list(combo) for combo in _combinations(sorted(six), PURCHASE_PLAN_PLAY)
        ]
        # recommended shape: six disjoint 5-number tickets from the ranking
        needed = PURCHASE_PLAN_TICKETS * PURCHASE_PLAN_PLAY
        wide = list(fusion_ranking[:needed])
        independent_tickets = [
            wide[index * PURCHASE_PLAN_PLAY : (index + 1) * PURCHASE_PLAN_PLAY]
            for index in range(PURCHASE_PLAN_TICKETS)
        ]
        return {
            "mode": "both",
            "period": str(fusion_source.period),
            "stake": PURCHASE_PLAN_TICKETS * 2.0,
            "current": {
                "label": f"{USER_RULE_TOTAL}号码 选{USER_RULE_PLAY} 复式",
                "numbers": list(six),
                "tickets": fushi_tickets,
                "realizable_rtp": 0.5108,
                "p_any_prize": 0.161582,
            },
            "alternative": {
                "label": f"{PURCHASE_PLAN_TICKETS}张独立 选{PURCHASE_PLAN_PLAY}",
                "numbers": wide,
                "tickets": independent_tickets,
                "realizable_rtp": 0.575334,
                "p_any_prize": 0.456656,
            },
            "ladder": fushi_ladder(),
            "cost_note": (
                "复式和独立票都是 6 注 = 12 元，钱完全一样。区别只是这 6 注覆盖 6 个号还是"
                " 30 个号。想用复式覆盖 30 个号需要 C(30,5)=142,506 注，那才是真的贵。"
            ),
            "near_miss_note": (
                "±1 位移的增益效率实测 = 1.00（ours6 1.006 / fusion16 1.000 / radius2 1.000）："
                "邻近号与随机号统计上无法区分。原因是任意一个号码本身就有 58.35% 的概率落在"
                "某个开奖号的 ±1 以内 —— 20/80 的开奖密度让「附近」成为默认状态。"
            ),
            "why": (
                "同样 12 元、同样选五：复式把返奖压在 6 中 6（每千期 0.13 次），"
                "可达返奖率 51.08%；6 张独立票每张各自有 1000 元档（每千期 3.87 次），"
                "可达返奖率 57.53%，中奖率从 16.16% 升到 45.67%。"
            ),
        }
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {"mode": "abstain", "reason": f"purchase plan unavailable: {type(exc).__name__}: {exc}"}


def _combinations(values: Sequence[int], size: int) -> list[tuple[int, ...]]:
    from itertools import combinations

    return [tuple(combo) for combo in combinations(values, size)]


def fushi_ladder(max_covered: int = 10) -> list[dict[str, Any]]:
    """Cost and probability for widening a 选五复式, so scaling is a visible choice.

    Widening 复式 raises the chance of a 1000+ payout in absolute terms but *lowers*
    it per yuan: C(covered,5) tickets grow much faster than the hit probability. That
    is the honest shape of "扩大池子" under a 复式 constraint.
    """
    ladder: list[dict[str, Any]] = []
    for covered in range(USER_RULE_TOTAL, max_covered + 1):
        stats = fushi_stats(covered, USER_RULE_PLAY)
        ladder.append(
            {
                "covered": covered,
                "tickets": stats.tickets,
                "stake": stats.stake,
                "p_any_prize": round(stats.p_any_prize, 6),
                "p_ge_top_tier": round(stats.p_top_tier, 6),
                "max_payout": stats.max_payout,
                "p_top_tier_per_yuan": round(stats.p_top_tier / stats.stake, 9),
            }
        )
    return ladder


# Fixed-odds Keno8 returns ~57.5 % for every play type, so the purchase decision is
# not about expected value -- it is about which shape of risk you want at a given
# budget. This menu states the shape for every structure available at that budget.
PURCHASE_BUDGET = 12.0


def purchase_menu_block(budget: float = PURCHASE_BUDGET) -> dict[str, Any]:
    """Every purchase structure reachable with ``budget`` yuan, with its real shape.

    A nominal RTP is not what a player receives: in 选九/选十 most of the published
    payout ratio sits in a top tier whose probability is ~1e-7. With 6 tickets you
    would need thousands of periods to see it once, so the return you can actually
    realise is far below the headline number. Two fields make that visible:

    * ``rtp_without_top_tier`` -- what you keep back if the top tier never lands.
    * ``expected_top_tier_per_1000`` -- how many periods, on average, before it does.

    选五's 1000-yuan tier expects ~3.9 hits per 1000 periods (reachable); 选十's
    5,000,000-yuan tier expects 0.0007 (never). Same headline RTP, different reality.
    """
    try:
        tickets = int(budget // 2)
        if tickets < 1:
            return {"budget": budget, "tickets": 0, "entries": []}
        entries: list[dict[str, Any]] = []
        for play in range(1, 11):
            if play * tickets > 80:
                continue
            stats = independent_stats(play, tickets)
            top = max(OFFICIAL_PRIZES[play])
            pmf = hit_probabilities(play)
            expected_top = round(tickets * 1000 * pmf[top], 4)
            without_top = _rtp_without_top_tier(play)
            entries.append(
                {
                    "label": stats.label,
                    "play": play,
                    "tickets": stats.tickets,
                    "rtp": round(stats.rtp, 6),
                    "rtp_without_top_tier": round(without_top, 6),
                    "top_tier": OFFICIAL_PRIZES[play][top],
                    "expected_top_tier_per_1000": expected_top,
                    # What you can actually count on: if the top tier arrives on
                    # average at least once per 1000 periods it is reachable and the
                    # headline RTP holds; otherwise treat it as never arriving.
                    "realizable_rtp": round(stats.rtp if expected_top >= 1.0 else without_top, 6),
                    "p_any_prize": round(stats.p_any_prize, 6),
                    "p_top_tier": round(stats.p_top_tier, 9),
                    "max_payout": stats.max_payout,
                    "payout_sd": round(stats.payout_sd, 4),
                }
            )
        # the operator's current structure, for side-by-side comparison
        current = fushi_stats(USER_RULE_TOTAL, USER_RULE_PLAY)
        top = max(OFFICIAL_PRIZES[USER_RULE_PLAY])
        pmf = hit_probabilities(USER_RULE_TOTAL)
        top_payoff = fushi_payout(USER_RULE_TOTAL, USER_RULE_PLAY, USER_RULE_TOTAL)
        fushi_expected_top = round(1000 * pmf[USER_RULE_TOTAL], 4)
        fushi_without_top = current.rtp - pmf[USER_RULE_TOTAL] * top_payoff / current.stake
        entries.append(
            {
                "label": f"{current.label}（当前）",
                "play": current.play,
                "tickets": current.tickets,
                "rtp": round(current.rtp, 6),
                "rtp_without_top_tier": round(fushi_without_top, 6),
                "top_tier": top_payoff,
                "expected_top_tier_per_1000": fushi_expected_top,
                "realizable_rtp": round(
                    current.rtp if fushi_expected_top >= 1.0 else fushi_without_top, 6
                ),
                "p_any_prize": round(current.p_any_prize, 6),
                "p_top_tier": round(current.p_top_tier, 9),
                "max_payout": current.max_payout,
                "payout_sd": round(current.payout_sd, 4),
            }
        )
        entries.sort(key=lambda row: -row["p_any_prize"])
        return {
            "budget": budget,
            "tickets": tickets,
            "entries": entries,
            "note": (
                "nominal RTP 处处约 57.5%，但选九/选十的返奖率大部分锁在几乎不会发生的顶档里；"
                "看 realizable_rtp 和 expected_top_tier_per_1000 才知道实际能拿回多少。"
                "realizable_rtp 的判定：顶档期望 >= 1 次/1000 期算可达，否则按不中处理。"
            ),
        }
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {"budget": budget, "tickets": 0, "entries": [], "error": f"{type(exc).__name__}: {exc}"}


def _rtp_without_top_tier(play: int) -> float:
    table = dict(OFFICIAL_PRIZES[play])
    table[max(table)] = 0.0
    return return_to_player(play, prizes=table)


# The operator's own rule: 融合线(3) + 冷号(2) + 残差线(1) -> 6 numbers -> 选五复式.
USER_RULE_TOTAL = 6
USER_RULE_SPLIT = {"fusion": 3, "cold": 2, "residual": 1}
USER_RULE_PLAY = 5


def user_rule_selection_block(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    """The 6 numbers for 选五复式, built by the operator's stated rule.

    Backtested over 1 805 periods in ``analysis/a10_user_rule.py``: 1.5075 mean hits
    against a 1.5000 null, the only one of the three tested selectors above the null,
    and the best P(>=4 hits) at 3.66 %. That is an at-null result, not an edge — but
    it does beat picking the fusion top-6, which is what the pipeline did before.

    Never raises: a failure here must not break the daily report.
    """
    try:
        current = {source.name: source for source in sources.current}
        fusion_source = current.get("fusion_line")
        if fusion_source is None:
            return {"mode": "abstain", "numbers": [], "reason": "fusion_line is not available"}

        fusion_scores = _scores_of(fusion_source)
        residual_scores = native.residual_attention_scores(fusion_scores)
        draws = [tuple(sorted(int(n) for n in source.actual_numbers)) for source in sources.historical if source.name == "fusion_line"]
        picks = select_user_rule(
            fusion_ranking=tuple(fusion_source.ranked_numbers),
            residual_ranking=tuple(native.ranked_numbers(residual_scores)),
            history=draws,
            total=USER_RULE_TOTAL,
            split=USER_RULE_SPLIT,
        )
        stats = fushi_stats(USER_RULE_TOTAL, USER_RULE_PLAY)
        return {
            "mode": "user_rule",
            "numbers": list(picks),
            "split": describe_split(USER_RULE_TOTAL, USER_RULE_SPLIT),
            "period": str(fusion_source.period),
            "play": f"选{USER_RULE_PLAY}复式",
            "tickets": stats.tickets,
            "stake": stats.stake,
            "rtp": round(stats.rtp, 6),
            "p_any_prize": round(stats.p_any_prize, 6),
            "p_top_tier": round(stats.p_top_tier, 9),
            "max_payout": stats.max_payout,
            "note": "backtest 1805 期 1.5075 命中 vs 1.5000 零假设；非 edge",
        }
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {
            "mode": "abstain",
            "numbers": [],
            "reason": f"user-rule selection unavailable: {type(exc).__name__}: {exc}",
        }


def _scores_of(source) -> dict[int, float]:
    """Recover a score map for a source, preferring its calibrated surface."""
    surface = getattr(source, "surface", None)
    if surface is not None and getattr(surface, "raw_scores", None):
        return {index + 1: float(value) for index, value in enumerate(surface.raw_scores)}
    ranking = tuple(source.ranked_numbers)
    return {number: float(len(ranking) - position) for position, number in enumerate(ranking)}


ADAPTIVE_WEIGHTS = {"fusion": 1.0, "cold": 1.0, "residual": 0.8}


def adaptive_selection_block(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    """Shadow comparator: per-period slot allocation instead of a fixed split.

    Over 1 805 periods this allocator converged to 33.4/33.3/33.3 across the three
    sources -- i.e. it decided they are interchangeable, which is the correct reading
    of the evidence. Its measured P(>=4 hits) was 3.21 % against 3.66 % for the fixed
    3/2/1 split, so the fixed rule stays the primary and this one is recorded for a
    head-to-head over real periods rather than replacing anything on a hunch.
    """
    try:
        current = {source.name: source for source in sources.current}
        fusion_source = current.get("fusion_line")
        if fusion_source is None:
            return {"mode": "abstain", "numbers": [], "reason": "fusion_line is not available"}
        fusion_ranking = tuple(fusion_source.ranked_numbers)
        residual_ranking = tuple(native.ranked_numbers(native.residual_attention_scores(_scores_of(fusion_source))))
        draws = [
            tuple(sorted(int(n) for n in source.actual_numbers))
            for source in sources.historical
            if source.name == "fusion_line"
        ]
        decision = allocate(
            {
                "fusion": fusion_ranking,
                "cold": cold_ranking(draws),
                "residual": residual_ranking,
            },
            total=USER_RULE_TOTAL,
            weights=ADAPTIVE_WEIGHTS,
        )
        payload = decision.as_dict()
        payload.update(
            {"mode": "adaptive", "period": str(fusion_source.period), "play": f"选{USER_RULE_PLAY}复式"}
        )
        return payload
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {
            "mode": "abstain",
            "numbers": [],
            "reason": f"adaptive allocation unavailable: {type(exc).__name__}: {exc}",
        }


# The five numbers that get played come from the integrated selector, not from one
# arbitrary line. Weights mirror the production fusion (mingpan 0.5 / data 1.5).
INTEGRATED_PICK = 5
INTEGRATED_SOURCE_NAMES = ("mingpan_line", "data_line", "fusion_line")
INTEGRATED_WEIGHTS = {"mingpan_line": 0.5, "data_line": 1.5, "fusion_line": 1.0}
INTEGRATED_HISTORY_PERIODS = 400


def integrated_selection_block(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    """The final ``pick`` numbers plus the evidence behind choosing them.

    Reciprocal-rank fusion by default; a single source only when it clears a
    Bonferroni-corrected bar on its own settled history. The history is strictly
    prior to the target period, which is what makes the switch honest rather than a
    chase of recent luck.

    Never raises: an integration failure must not break the daily report.
    """
    try:
        current = {source.name: source for source in sources.current}
        rankings = {
            name: current[name].ranked_numbers
            for name in INTEGRATED_SOURCE_NAMES
            if name in current
        }
        if not rankings:
            return {
                "mode": "abstain",
                "numbers": [],
                "reason": "no primary line is available for this period",
            }
        history: dict[str, list[int]] = {}
        for name in rankings:
            rows = sorted(
                (source for source in sources.historical if source.name == name),
                key=lambda source: int(source.period),
            )[-INTEGRATED_HISTORY_PERIODS:]
            history[name] = [
                len(set(source.top(INTEGRATED_PICK)) & source.actual_numbers) for source in rows
            ]
        decision = select(
            rankings,
            pick=INTEGRATED_PICK,
            history=history,
            weights=INTEGRATED_WEIGHTS,
        )
        payload = decision.as_dict()
        # Derive the period from the sources themselves rather than from config:
        # this block must not depend on target_block() succeeding.
        payload["period"] = str(next(iter(current.values())).period) if current else None
        payload["pick"] = INTEGRATED_PICK
        return payload
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {
            "mode": "abstain",
            "numbers": [],
            "reason": f"integrated selection unavailable: {type(exc).__name__}: {exc}",
        }


def regime_block(config: AppConfig) -> dict[str, Any]:
    """Record the pooled-vs-segmented decision for this draw.

    The switch is evidence-gated (two independent tests must agree), so on
    stationary data this reports ``pooled`` with ``shrinkage=0``: fit on all
    history and trust nothing beyond the uniform null. It is recorded on every
    refresh so a real regime change is visible the day it starts rather than being
    inferred later from a losing streak.

    Never raises: a regime evaluation failure must not break the daily report.
    """
    try:
        draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
        decision = estimate_regime([tuple(draw.numbers) for draw in draws])
    except Exception as exc:  # noqa: BLE001 - reporting must survive any input problem
        return {
            "mode": "pooled",
            "window": None,
            "shrinkage": 0.0,
            "reason": f"regime evaluation unavailable: {type(exc).__name__}: {exc}",
        }
    return decision.as_dict()


def load_main_arch_oos_edge(config: AppConfig) -> dict[str, Any] | None:
    path = Path(config.paths.reports_dir).parent / OOS_EDGE_REPORT
    if not path.exists():
        path = Path(config.paths.reports_dir) / OOS_EDGE_REPORT.split("/", 1)[1]
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    vs_random = data.get("vs_random_per_policy") or {}
    if not isinstance(vs_random, dict) or not vs_random:
        return None
    significant = data.get("significant_policies_after_bonferroni") or []
    n_policies = data.get("n_policies") or len(vs_random)
    top_policies = sorted(
        vs_random.items(), key=lambda item: -float(item[1].get("z_vs_theory", 0.0))
    )[:3]
    return {
        "source_report": str(path),
        "n_periods": data.get("n_periods"),
        "period_range": data.get("period_range"),
        "n_policies": n_policies,
        "n_significant_bonferroni": len(significant),
        "bonferroni_threshold": data.get("bonferroni_threshold"),
        "random_baseline": data.get("random_baseline_h_80_20_5"),
        "top_policies": [
            {
                "name": name,
                "mean_hits": float(payload.get("mean_hits_policy", 0.0)),
                "z_vs_theory": float(payload.get("z_vs_theory", 0.0)),
                "hit_ge4_rate": float(payload.get("hit_ge_4_rate", 0.0)),
                "hit_ge5_rate": float(payload.get("hit_ge_5_rate", 0.0)),
                "p_one_sided": float(payload.get("p_method_not_better_than_random", 1.0)),
            }
            for name, payload in top_policies
        ],
    }


def select_three_lines(
    archived: ArchivedThreeLineReport | None,
    native: tuple[LineResult, ...],
    history_latest: str | None,
    *,
    mode: str = "archive",
    period_index: PeriodIndex | None = None,
) -> ThreeLineSelection:
    if mode not in {"native", "archive"}:
        raise ValueError("three-line mode must be 'native' or 'archive'")
    if mode == "native":
        return ThreeLineSelection(native, "native", "explicit_native_mode", None)
    if archived is None:
        raise FileNotFoundError("archive three-line report is required in archive mode")
    lag = archive_lag_periods(archived, history_latest, period_index)
    if lag not in (None, 0):
        raise ValueError(f"archive three-line report is stale by {lag} periods")
    return ThreeLineSelection(tuple(archived.lines), "archive", None, lag)


def archive_lag_periods(
    archive: ArchivedThreeLineReport,
    history_latest: str | None,
    period_index: PeriodIndex | None = None,
) -> int | None:
    scope = archive.scope.get("scope")
    if not isinstance(scope, list) or not scope or history_latest is None:
        return None
    archive_latest = str(scope[-1])
    if archive_latest == history_latest:
        return 0
    if period_index is None:
        raise ValueError("period index is required to compare different periods")
    return period_index.distance(archive_latest, history_latest)


def history_latest_period(config: AppConfig) -> str | None:
    try:
        latest = LotteryHistoryRepository(config.paths.raw_history).latest_settled()
    except (FileNotFoundError, ValueError):
        return None
    return str(latest.period)


def history_period_index(config: AppConfig) -> PeriodIndex:
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    return PeriodIndex.from_periods(draw.period for draw in draws)


def inherit_archive_calibration(
    native: Sequence[LineResult],
    archived: Sequence[LineResult],
) -> tuple[LineResult, ...]:
    archived_by_key = {line.key: line for line in archived}
    merged: list[LineResult] = []
    for line in native:
        archive_line = archived_by_key.get(line.key)
        merged.append(
            LineResult(
                key=line.key,
                label=line.label,
                pool12=line.pool12,
                metric=line.metric,
                method=line.method,
                calibration=line.calibration,
                source=line.source,
                config=line.config,
            )
        )
    return tuple(merged)


def merge_native_calibration(
    archived: Sequence[LineResult],
    native: Sequence[LineResult],
) -> tuple[LineResult, ...]:
    native_by_key = {line.key: line for line in native}
    merged: list[LineResult] = []
    for line in archived:
        source = native_by_key.get(line.key)
        merged.append(
            LineResult(
                key=line.key,
                label=line.label,
                pool12=line.pool12,
                metric=line.metric,
                method=line.method,
                calibration=line.calibration,
                source=line.source,
                config=line.config,
            )
        )
    return tuple(merged)


def write_daily_report(config: AppConfig, report: Mapping[str, Any]) -> dict[str, str]:
    daily_dir = config.paths.reports_dir / "daily_keno8"
    json_path = daily_dir / "keno8_daily_prediction_report.json"
    md_path = daily_dir / "keno8_daily_prediction_report.md"
    write_json(json_path, dict(report))
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def line_payload(line: LineResult) -> dict[str, Any]:
    return {
        "key": line.key,
        "label": line.label,
        "pool12": list(line.pool12),
        "pick5": list(line.pool12[:5]),
        # Wider shortlist. Expected pool hits = width * 20/80, so 12 -> 16 lifts 3.00
        # to 4.00 and P(>=5 of the pool hit) from 13.97% to 36.27% at zero extra cost;
        # the pool is a shortlist, not tickets. ``pool12`` stays for existing consumers.
        "pool": list(line.pool or line.pool12),
        "pool_width": len(line.pool or line.pool12),
        "wide_validation": dict(line.wide_metric or {}),
        "validation": dict(line.metric),
        "calibration": dict(line.calibration or {}),
        "method": line.method,
        "source": line.source,
        "config": dict(line.config or {}),
    }


def residual_payload(result: ResidualResult) -> dict[str, Any]:
    return {
        "source": "residual_attention",
        "type": "pool12_ge5",
        "ticket": {"pool12": list(result.pool12), "pool10": list(result.pool12[:10]), "pick5": list(result.pool12[:5])},
        "pool12_metric": dict(result.metric),
        "source_note": result.source,
        "feature_matrix": dict(result.metadata),
    }


def source_summary(sources: SourceSet) -> dict[str, Any]:
    return {
        "current_count": len(sources.current),
        "historical_count": len(sources.historical),
        "current_names": [source.name for source in sources.current],
    }


def combine_production_gate(
    calibration_gate: Mapping[str, Any],
    *,
    evidence_status: PromotionStatus,
    target_period: str,
    evidence_period: str,
) -> dict[str, Any]:
    if not target_period or not evidence_period:
        raise ValueError("target_period and evidence_period are required")
    calibration_mode = str(calibration_gate.get("ticket_mode") or "")
    if not calibration_mode:
        raise ValueError("calibration gate missing ticket_mode")
    period_matches = target_period == evidence_period
    enabled = (
        evidence_status == "promoted"
        and calibration_mode == "ticket_output_enabled"
        and period_matches
    )
    failed = []
    if evidence_status != "promoted":
        failed.append(f"evidence_status:{evidence_status}")
    if calibration_mode != "ticket_output_enabled":
        failed.append(f"calibration_mode:{calibration_mode}")
    if not period_matches:
        failed.append("period_mismatch")
    return {
        "ticket_mode": "ticket_output_enabled" if enabled else "observation_only",
        "evidence_status": evidence_status,
        "target_period": target_period,
        "evidence_period": evidence_period,
        "period_matches": period_matches,
        "failed_checks": failed,
        "calibration": dict(calibration_gate.get("calibration") or {}),
    }


def daily_decision_gate(
    lines: Sequence[LineResult],
    config: AppConfig,
    *,
    target_period: str | None = None,
) -> dict[str, Any]:
    required = (
        "train_ece", "holdout_ece", "brier_skill_score", "producer_id", "model_hash", "calibrator_hash",
        "topk_paired_lift", "recent_block_lifts", "target_period", "trained_through", "input_hash", "selection_independent",
        "probability_source",
    )
    checks: dict[str, bool] = {}
    failed: list[str] = []
    rows = [line.calibration or {} for line in lines]
    for index, row in enumerate(rows):
        for field in required:
            checks[f"line_{index}_{field}"] = field in row and row[field] not in (None, "")
            if not checks[f"line_{index}_{field}"]:
                failed.append(f"line_{index}_{field}")
    identities_complete = all(
        all(
            row.get(field)
            for field in (
                "producer_id",
                "model_hash",
                "calibrator_hash",
            )
        )
        for row in rows
    )
    checks["identities_complete"] = (
        identities_complete
        and len(rows) == len(lines)
    )
    if not checks["identities_complete"]:
        failed.append("identities_complete")
    for index, row in enumerate(rows):
        checks[f"line_{index}_ranking_lift_positive"] = float(row.get("topk_paired_lift") or 0.0) > 0
        blocks = row.get("recent_block_lifts") or []
        checks[f"line_{index}_stable_blocks"] = len(blocks) == 2 and min(float(value) for value in blocks) >= 0
        checks[f"line_{index}_target_fresh"] = target_period is None or str(row.get("target_period") or "") == target_period
        checks[f"line_{index}_selection_independent"] = row.get("selection_independent") is True
        for name in ("ranking_lift_positive", "stable_blocks", "target_fresh", "selection_independent"):
            key = f"line_{index}_{name}"
            if not checks[key]:
                failed.append(key)
    if failed:
        return {"ticket_mode": "observation_only", "calibration": {"allowed": False, "reason": "calibration_evidence_incomplete", "checks": checks, "failed_checks": failed, "required_fields": list(required)}}
    train_ece = max(float(row["train_ece"]) for row in rows)
    holdout_ece = max(float(row["holdout_ece"]) for row in rows)
    brier_skill = min(float(row["brier_skill_score"]) for row in rows)
    gate_config = config.evaluation.calibration
    decision = gate_by_calibration(
        train_ece=train_ece,
        holdout_ece=holdout_ece,
        brier_skill_score=brier_skill,
        ece_threshold=gate_config.ece_threshold,
        relative_limit=gate_config.relative_limit,
    )
    return {
        "ticket_mode": "ticket_output_enabled" if decision.allowed else "observation_only",
        "calibration": {**decision.__dict__, "checks": checks, "failed_checks": [] if decision.allowed else [decision.reason]},
    }


def ece_pair(row: Mapping[str, Any]) -> tuple[float, float] | None:
    if "train_ece" in row and "holdout_ece" in row:
        return (float(row["train_ece"]), float(row["holdout_ece"]))
    if "ece" in row:
        value = float(row["ece"])
        return (value, value)
    return None


def format_markdown(report: Mapping[str, Any]) -> str:
    target = report["target"]
    lines = [
        "# Keno8 Daily Prediction Report",
        "",
        f"- target: {target.get('period')} / {target.get('date', '')}",
        f"- generated_at: {report['generated_at']}",
        "",
        "## Three Lines",
        "",
        "| line | pool12 | metric |",
        "|---|---|---:|",
    ]
    for row in report["three_lines"]:
        lines.append(f"| {row['label']} | {nums(row['pool12'])} | {metric(row['validation'])} |")
    lines.extend(["", "## Residual Attention", ""])
    for row in report["experiment_lines"]:
        lines.append(f"- {row['source']}: {nums(row['ticket']['pool12'])} / {metric(row['pool12_metric'])}")
    gate = report.get("decision_gate") or {}
    if gate:
        calibration = gate.get("calibration") or {}
        lines.extend(["", "## Decision Gate", ""])
        lines.append(f"- ticket_mode: {gate.get('ticket_mode')}")
        lines.append(f"- calibration_reason: {calibration.get('reason')}")
    edge = report.get("main_arch_oos_edge")
    if edge:
        lines.extend(["", "## Main Architecture OOS Edge (Stage74)", ""])
        period_range = edge.get("period_range") or []
        lines.append(
            f"- 240-period walk-forward OOS, {edge.get('n_significant_bonferroni')}/{edge.get('n_policies')} policy 过 Bonferroni "
            f"(α={edge.get('bonferroni_threshold'):.4f})"
        )
        baseline = edge.get("random_baseline") or {}
        if baseline:
            lines.append(
                f"- random ticket baseline E[hits]={baseline.get('E'):.2f}, σ={baseline.get('sigma'):.3f} "
                f"(H(80,20,5) hypergeometric)"
            )
        if period_range:
            lines.append(f"- 评估区间: {period_range[0]} ~ {period_range[-1]}")
        lines.append("")
        lines.append("| Policy | mean_hits | z vs theory | hit≥4 rate | hit≥5 rate | p_1sided |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in edge.get("top_policies", []):
            lines.append(
                f"| `{row['name']}` | {row['mean_hits']:.3f} | {row['z_vs_theory']:+.2f}σ | "
                f"{row['hit_ge4_rate']:.1%} | {row['hit_ge5_rate']:.1%} | {row['p_one_sided']:.4f} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def nums(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def metric(row: Mapping[str, Any]) -> str:
    if not row:
        return ""
    return " ".join(f"{key}={row[key]}" for key in ("avg", "ge5", "ge4", "zero", "min") if key in row)
