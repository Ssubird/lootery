"""Falsified-signal run guard.

防止后续 Stage 重做已经被 walk-forward + paired bootstrap 否决的信号家族。
来源：实验总结.md §2 "已证伪信号清单"。

用法：
    from co_data_mingpan.evaluation.run_guard import assert_not_falsified
    assert_not_falsified("hot_ticket_g1", context="stage46_meta_router")
    # 或：
    from co_data_mingpan.evaluation.run_guard import check_signals
    report = check_signals(["freq60", "gap_cold", "motif_lookahead"])

guard 行为：
    - mode="raise"（默认）：触发 FalsifiedSignalError
    - mode="warn"：打印 stderr 警告，允许继续（用于 research-only 标注 promote_blocked）
    - 经环境变量 LOTTERYGPT_RUN_GUARD=off 可全局关闭（仅供已知 research bypass，禁用 production）
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterable


class FalsifiedSignalError(RuntimeError):
    """raised when a guarded signal family is used in a production-path call."""


@dataclass(frozen=True)
class FalsifiedRecord:
    family: str
    aliases: tuple[str, ...]
    stage: str
    method: str
    evidence: str
    artifact: str
    promote_blocked: bool = True


_FALSIFIED: tuple[FalsifiedRecord, ...] = (
    FalsifiedRecord(
        family="hot_historical_ticket",
        aliases=("hot_ticket", "g1_ticket", "g2_ticket", "g3_ticket", "watchlist_static"),
        stage="stage38",
        method="walk-forward OOS lift",
        evidence="lift ≈ 0.89× ; 无可利用预测力",
        artifact="reports/experiments/v66_pattern_mining_20260520/",
    ),
    FalsifiedRecord(
        family="pair_lift_hub_score",
        aliases=("pair_lift", "hub_score", "g1_forensic", "pair_prev120"),
        stage="stage38",
        method="walk-forward OOS audit",
        evidence="lift ≈ 0.89× ; 不作为 verifier feature",
        artifact="reports/experiments/v66_pattern_mining_20260520/",
    ),
    FalsifiedRecord(
        family="set_level_hgbt",
        aliases=("set_ticket_model", "stage42_hgbt", "set_hgbt"),
        stage="stage42 / stage42b",
        method="rolling walk-forward (4 配置) + paired bootstrap",
        evidence="single-fold 1.43× → p>0.33 全配置否决",
        artifact="reports/experiments/v77_stage42b_oos_validate_20260520/",
    ),
    FalsifiedRecord(
        family="short_term_trailing_hit_rate",
        aliases=(
            "trailing_K20_hit4plus_rate",
            "trailing_K50_hit4plus_rate",
            "trailing_K100_hit4plus_rate",
            "recent5",
            "freq60",
            "freq120",
            "freq240",
            "gap_hot",
            "gap_cold",
            "freq60_minus240",
        ),
        stage="stage44",
        method="12 变体 paired bootstrap",
        evidence="p>0.24 全否决；K=50 marginal 信号集中在单 chunk，去掉后消失",
        artifact="reports/experiments/v76_stage44_short_term_reversion_roi_20260520/",
    ),
    FalsifiedRecord(
        family="regime_phase_switching",
        aliases=(
            "regime_switch",
            "phase_detection",
            "periodicity",
            "seasonal_cycle",
            "refit_per_phase",
            "regime_conditional_betting",
            "good_phase_timing",
        ),
        stage="stage129",
        method="三道门：存在性(过度离散/ACF/周期图) + 可识别性(滚动窗口条件检验 + iid null 校准) + 效应量上限",
        evidence=(
            "离散指数 1.00~1.05 全 |z|<1.4 ; ACF max|z|=2.498 < null 均值 2.588 ; "
            "周期图 4 序列观测峰值全低于 null p95 ; "
            "事后最好连续 30/60/120 期不优于 iid 模拟 (z<=+1.64) ; "
            "条件检验朴素 z=+5.662 但同流程 iid null max|z| 均值 5.372 → p=0.389 "
            "(重叠滚动窗口使朴素 SE 低估约 4×) ; "
            "效应量上限 +0.90% vs 打平所需 +73.9%，差 82 倍"
        ),
        artifact="reports/experiments/regime_phase_20260820/findings.md",
    ),
    FalsifiedRecord(
        family="cold_rank_slice_grid",
        aliases=(
            "cold_slice",
            "cold30",
            "cold40",
            "cold50",
            "cold60",
            "cold_window_sweep",
            "coldness_rank_position",
            "omission_rank_slice",
            "dynamic_cold_window",
            "ewma_coldness",
        ),
        stage="stage128",
        method="10272 配置整网格 + 期序置换 null(300) + 诚实分半 + walk-forward + 定向单检验",
        evidence=(
            "网格最优 ewma0.98 a=48 y=10 z=+3.588 但 null max|z| 中位=3.674 → p=0.608 ; "
            "分半挑选段 |z|=2.8~3.5 带到检验段仅 +1.13 且一向符号翻转 ; "
            "walk-forward 选中配置 vs 随机配置配对 z=-0.263/+0.089/-0.182 ; "
            "定向单检验 16 冷度定义最强 count100 p=0.0418 不过 Bonferroni 0.0031"
        ),
        artifact="reports/experiments/cold_slice_grid_20260820/findings.md",
    ),
    FalsifiedRecord(
        family="short_term_ewma_reversion",
        aliases=("ewma_hit_rate", "zscore_reversion"),
        stage="stage44",
        method="paired bootstrap",
        evidence="p>0.24 全否决",
        artifact="reports/experiments/v76_stage44_short_term_reversion_roi_20260520/",
    ),
    FalsifiedRecord(
        family="mingpan_iztro_solo_or_fusion",
        aliases=("iztro_mingpan", "mingpan_only", "iztro_fusion"),
        stage="hit5_study",
        method="240 期 OOS",
        evidence="top5_ge5=0/240 ; 融合后稀释 data 信号",
        artifact="docs/v7_hit5_coverage_exploration_report.md",
    ),
    FalsifiedRecord(
        family="mingpan_param_search_delta_t",
        aliases=(
            "mingpan_delta_t",
            "mingpan_birthday_offset",
            "stage53_mingpan_delta_t",
            "mingpan_pillar_offset_search",
        ),
        stage="stage53",
        method="phase1 null falsification gate (240 期 holdout vs 1000 random Δt null)",
        evidence=(
            "best Δt=31 avg_hit=3.0083 = null max ; z=1.56σ (<2σ 显著门) ; "
            "真实搜索空间=60 distinct mingpan configs (Δt mod 60 决定 pillar) ; "
            "top-6 全是同等价类 → 经典 selection bias / PBO"
        ),
        artifact="reports/experiments/v87_stage53_mingpan_delta_t_search/stage53_phase1_report.json",
    ),
    FalsifiedRecord(
        family="cross_lottery_rng_correlation",
        aliases=(
            "cross_lottery_corr",
            "lottery_cross_correlation",
            "shared_rng_lottery",
            "cross_lottery_hash_xor",
            "stage54_cross_lottery",
        ),
        stage="stage54",
        method="phase1 同日 cross-correlation null gate (3 对中福彩 + 1000 bootstrap shuffle null)",
        evidence=(
            "kl8↔ssq (n=838) max|C|=0.1221 @ 18.6%pct (< null mean 0.1318) ; "
            "kl8↔3d (n=1954) max|C|=0.0796 @ 68.8%pct ; kl8↔7lc (n=838) max|C|=0.1243 @ 48.7%pct ; "
            "全部 obs 远低于 null p95 ; "
            "物理 prior: 全机械摇号 + 设备完全独立 (Stresa/Topaze/Ipomee 三种不同机) + 不同球批次 + 双组公证员"
        ),
        artifact="reports/experiments/v88_stage54_cross_lottery_correlation/stage54_phase1_report.json",
    ),
    FalsifiedRecord(
        family="uniform_count_distribution",
        aliases=("number_count_uniform_test",),
        stage="hit5_study",
        method="1949 期 vs uniform null",
        evidence="std 18.4 obs vs 19.1 random, 1σ 内 ; 无抽奖偏差可用",
        artifact="docs/v7_hit5_coverage_exploration_report.md",
    ),
    FalsifiedRecord(
        family="residual_top3_fill2_augmentation",
        aliases=("stage35_aug_top3_fill2",),
        stage="stage35",
        method="last60 ROI before/after augmentation",
        evidence="ROI +0.467 → +0.158 ; protected_depth∈{5,8} 已锁尾段",
        artifact="docs/claude_方案_stage35_ceiling_experiments_2026-05-19.md",
    ),
    FalsifiedRecord(
        family="motif_lookahead_training_injection",
        aliases=("motif_lookahead", "motif8_w120", "motif10_w120", "stage40b_motif"),
        stage="stage40b",
        method="walk-forward mean lift",
        evidence="0.963 < 1.10 ; training_injection_allowed=False",
        artifact="reports/experiments/v71_stage40b_motif_lookahead_audit/",
    ),
    FalsifiedRecord(
        family="swap_budget_rerank",
        aliases=(
            "swap_budget",
            "swap_budget_rerank",
            "conservative_insert",
            "consensus_insert",
            "pair_insert",
            "pairwise_insert",
            "blend_insert",
            "organic_insert",
            "kill_main",
            "stage75_swap_budget",
            "stage73_rerank_plan",
        ),
        stage="stage78",
        method="train/test split 120/120 + paired bootstrap (5000) + Bonferroni α=0.05/196 + Gumbel max-of-N null (n=196, 10000 iters)",
        evidence=(
            "196 配置中 0 个过 Bonferroni（最小 p=0.0014 vs 阈值 2.6e-4）; "
            "top-1 test delta +0.4333 vs max-of-N H0 p=0.9972 (H0 mean +0.6252); "
            "fat-tail 假阳性 ; Stage75 plan matrix 的 top 全部回归到噪声"
        ),
        artifact="reports/stage78_swap_budget_falsification_recheck/final_report.md",
    ),
    FalsifiedRecord(
        family="single_source_standalone_rerank",
        aliases=(
            "pair_lift_w240",
            "organic_purchase",
            "organic_balanced",
            "blend_pair_organic",
            "pairwise_model",
            "dbscan_hot_kill",
            "stage80a_single_source",
        ),
        stage="stage80a",
        method="240 期 walk-forward + train/test paired bootstrap + Bonferroni α=0.05/24 + max-of-N null (n=24)",
        evidence=(
            "6 source × 4 pool = 24 tests，0 过 Bonferroni ; "
            "pair_lift_w240 单独反而 -0.250 (与 [反向实验到换号优化阶段报告] 报告的 +0.292 符号相反) ; "
            "原报告的『提升』实际来自『保护 stage39 top10』结构，不在 pair/organic source 本身"
        ),
        artifact="reports/stage80a_source_signal_falsification/final_report.md",
    ),
    FalsifiedRecord(
        family="stage22b_multiplier_doubling",
        aliases=(
            "stage22b_multiplier",
            "multiplier_doubling",
            "multiplier_10",
            "stage22b_ticket_pool_expand_via_multiplier",
            "path1_multiplier10",
        ),
        stage="path1_multiplier10_validate",
        method="直接对比 baseline (mult=5) 和 new (mult=10) 的 stage22b_xuan5_policy_rows.json 全字段",
        evidence=(
            "multiplier 只控 stake (10→20 元)，candidate ticket pool 完全不变 ; "
            "2400/2400 ticket 100% 相同，hits mismatch=0 ; "
            "A 报告关于『multiplier 翻倍 → ticket pool 翻倍 → hit≥4 11.2%→18-22%』是概念错误 ; "
            "扩 pool 必须改 xuan5_ticket_policy.py 让每 policy 输出 top-2/top-3，或加新 policy"
        ),
        artifact="reports/path1_multiplier10_validate/final_report.md",
    ),
    FalsifiedRecord(
        family="candidate_pool_simple_expansion",
        aliases=(
            "candidate_pool_target_200",
            "pool_target_size_double",
            "stage39_pool_expand",
            "path4_pool200",
            "candidate_pool_expansion_simple",
        ),
        stage="path4_pool200_validate",
        method="240 期 paired bootstrap + Bonferroni vacuous + fat-tail，baseline (target=100) vs new (target=200)",
        evidence=(
            "candidate pool avg 94.57→177.47 (实际扩 88%) ; "
            "ml_verifier hit≥4 rate 反而 6.25%→5.83% (-0.42pp) ; "
            "paired bootstrap z=+0.41σ p=0.389 远低于 0.05 ; "
            "扩 pool 不解决 hit rate 瓶颈，stage39 GBM 已把当前 candidate 信号挖干净，多 candidate 只是稀释"
        ),
        artifact="reports/path4_pool200_validate/final_report.md",
    ),
    FalsifiedRecord(
        family="stage22b_candidate_mode_switch",
        aliases=(
            "candidate_mode_stage14_full",
            "stage14_full_mode",
            "stage22b_stage14_full",
            "path2_stage14_full",
        ),
        stage="path2_stage14_full_validate",
        method="直接对比 baseline (fast_gpt_sources) vs new (stage14_full) 的 stage22b_xuan5_policy_rows.json 全字段",
        evidence=(
            "240 × 10 = 2400 ticket 100% 相同 (0 different) ; "
            "hit≥4 rate 都是 11.25%，hit≥5 都是 1.67% ; "
            "candidate_mode 在 stage22b 这层是 no-op（xuan5 policy 写死每 policy 取 top-5）"
        ),
        artifact="reports/path2_stage14_full_validate/final_report.md",
    ),
    FalsifiedRecord(
        family="dynamic_source_weighting",
        aliases=(
            "randomness_aware_weighting",
            "adaptive_source_weighting",
            "rolling_source_weights",
            "shrinkage_source_weights",
        ),
        stage="source_weight_audit",
        method="multi-configuration development selection followed by held-out comparison",
        evidence=(
            "dynamic source weighting reopens short-window persistence and max-of-N selection; "
            "production promotion is permanently blocked. Only one preregistered lambda=0.97 "
            "candidate may be recorded in a 120-period forward registry, observation-only."
        ),
        artifact="reports/experiments/randomness_aware_source_audit/",
    ),
    FalsifiedRecord(
        family="overlap_anomaly_next_period",
        aliases=(
            "adjacent_overlap_signal",
            "high_repeat_anomaly",
            "prev_period_copy",
            "overlap_ge11",
        ),
        stage="stage86",
        method="overlap≥θ(8/9/10/11)×pick(5/10) 8 配置 permutation null + Bonferroni",
        evidence=(
            "相邻期高重复触发后照前期号买下期 ROI -0.70~-1.0，比非触发期(-0.48)更差 ; "
            "lift 全负，permutation p≥0.26 全 ≥0.05，0/8 过 Bonferroni ; "
            "≥11 重复 1961 对里 3 次 vs 泊松期望 2.44，号码层 iid 自然尾巴，非可利用信号 "
            "(与江西销量异常本质不同：那是销量层人为异常且事后也不预测号码)"
        ),
        artifact="reports/experiments/v92_stage86_overlap_anomaly_roi/stage86_report.json",
    ),
    FalsifiedRecord(
        family="in_ticket_number_modification",
        aliases=(
            "manual_number_tweak",
            "ticket_modify_rules",
            "shift_min_number",
            "shift_max_number",
            "swap_to_coldest",
            "swap_to_hottest",
            "swap_to_longest_gap",
            "swap_to_prev_repeat",
            "whole_ticket_shift",
        ),
        stage="stage130",
        method=(
            "16 条只用开奖前信息的确定性改号规则 × 1353 注干净段基准票"
            "(123 期 >2026098 × 11 policy) + 期序置换 null n=400"
            "(每次置换重跑全部 16 条规则再取最好，把 max-of-16 挑选效应算进 null)"
        ),
        evidence=(
            "Δ平均命中 观测最优 0.0769 vs null 中位 0.1722 -> p=0.9750 FAIL ; "
            "Δhit>=4 观测最优 +7 vs null 均值 +13.29 -> p=0.7700 FAIL ; "
            "观测比纯噪声的挑选效应还小一半 ; "
            "解析上必然：每个号被开出概率恒为 20/80，换号失去与得到精确相等，"
            "E[命中]=5×20/80=1.25 对任何 5 号组合恒成立 ; "
            "与 swap_budget_rerank(换整批票)、stage124(筛掉哪些票) 是不同族，此族测的是"
            "在一注确定的票上改号"
        ),
        artifact="reports/experiments/ticket_modification_20260821/findings.md",
    ),
)


_ALIAS_INDEX: dict[str, FalsifiedRecord] = {}
for _record in _FALSIFIED:
    for _alias in (_record.family, *_record.aliases):
        _ALIAS_INDEX[_alias.lower()] = _record


def _guard_disabled() -> bool:
    return os.environ.get("LOTTERYGPT_RUN_GUARD", "").lower() == "off"


def lookup(signal_name: str) -> FalsifiedRecord | None:
    return _ALIAS_INDEX.get(signal_name.lower())


def assert_not_falsified(signal_name: str, *, context: str = "", mode: str = "raise") -> None:
    record = lookup(signal_name)
    if record is None:
        return
    message = _format_message(signal_name, record, context)
    if _guard_disabled() or mode == "warn":
        print(f"[run_guard] WARN: {message}", file=sys.stderr)
        return
    raise FalsifiedSignalError(message)


@dataclass(frozen=True)
class GuardReport:
    checked: tuple[str, ...]
    hits: tuple[tuple[str, FalsifiedRecord], ...]

    @property
    def has_hits(self) -> bool:
        return bool(self.hits)

    def format(self) -> str:
        if not self.hits:
            return f"[run_guard] OK: 检查 {len(self.checked)} 个信号，无 falsified 命中。"
        lines = [f"[run_guard] {len(self.hits)} 个信号在已证伪清单中："]
        for name, record in self.hits:
            lines.append(f"  - {name}  →  {record.family} ({record.stage}, {record.evidence})")
            lines.append(f"      artifact: {record.artifact}")
        return "\n".join(lines)


def check_signals(signal_names: Iterable[str], *, context: str = "") -> GuardReport:
    checked = tuple(signal_names)
    hits = tuple(
        (name, record) for name in checked if (record := lookup(name)) is not None
    )
    return GuardReport(checked=checked, hits=hits)


def list_falsified() -> tuple[FalsifiedRecord, ...]:
    return _FALSIFIED


def _format_message(signal_name: str, record: FalsifiedRecord, context: str) -> str:
    parts = [
        f"signal '{signal_name}' 属于已证伪家族 '{record.family}' ({record.stage})",
        f"证据: {record.evidence}",
        f"artifact: {record.artifact}",
    ]
    if context:
        parts.append(f"context: {context}")
    parts.append("如确需 research-only 复扫，设置 LOTTERYGPT_RUN_GUARD=off 或传 mode='warn'。")
    return " | ".join(parts)
