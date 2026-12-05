"""Evidence gate for promoting / shadowing / rejecting audit policies.

依据 Stage65-140 的反复证伪教训：任何"新规则 / 新信号"在贴进生产前必须
通过一组显式证据门槛，避免 max-of-N / cherry-pick / look-ahead 死灰复燃。
本模块是程序级守门：把"该信多少"转成确定性的状态机：

    promoted  → 全部规则通过，允许进生产
    shadow    → 观测期不足（forward < FORWARD_MIN_PERIODS），只挂影子
    abstain   → null 未匹配 / 候选数未申报 / Bonferroni 不过 / CI 含 0
    rejected  → 规则在评估后被改动（commit sha 漂移），整批作废

不引入任何静默 fallback：sha 拿不到就显式拒绝，不让"未知"被当成"通过"。
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable, Literal, Mapping

from co_data_mingpan.evaluation.constrained_null import MatchedNullResult

# --- 门槛常量（显式可调，禁静默） ---
FORWARD_MIN_PERIODS = 120
BONFERRONI_ALPHA = 0.05
NOT_APPLICABLE_NULL = "not-applicable"

PromotionStatus = Literal["promoted", "shadow", "abstain", "rejected"]


@dataclass(frozen=True)
class EvidenceRecord:
    """一条候选政策的全部决策证据（冻结后不可再改）。"""

    policy_id: str
    null_id: str
    candidate_count: int
    development_periods: tuple[str, ...]
    holdout_periods: tuple[str, ...]
    forward_periods: tuple[str, ...]
    rules_frozen_at: str
    metrics: MatchedNullResult
    rules_fingerprint: str
    current_rules_fingerprint: str


@dataclass(frozen=True)
class EvidenceDecision:
    status: PromotionStatus
    checks: Mapping[str, str]
    failed_checks: tuple[str, ...]


@dataclass(frozen=True)
class Rule:
    """单条晋升规则：name 用于失败时定位，check_fn 返回 True 才放行。"""

    name: str
    check_fn: Callable[[EvidenceRecord], bool]


def current_commit_sha() -> str:
    """从 git 读取当前 HEAD 的 commit sha；拿不到就显式抛错（不静默降级）。"""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    sha = completed.stdout.strip()
    if not sha:
        raise RuntimeError("git rev-parse HEAD returned empty sha")
    return sha


PROMOTION_RULES: tuple[Rule, ...] = (
    Rule(
        name="null_is_matched",
        check_fn=lambda record: record.null_id != NOT_APPLICABLE_NULL,
    ),
    Rule(
        name="candidate_declared",
        check_fn=lambda record: record.candidate_count >= 1,
    ),
    Rule(
        name="forward_min_periods",
        check_fn=lambda record: len(record.forward_periods) >= FORWARD_MIN_PERIODS,
    ),
    Rule(
        name="bonferroni_survives",
        check_fn=lambda record: record.metrics.paired_permutation_p
        * record.candidate_count
        < BONFERRONI_ALPHA,
    ),
    Rule(
        name="ci_excludes_zero",
        check_fn=lambda record: record.metrics.block_bootstrap_ci95[0] > 0.0,
    ),
    Rule(
        name="rules_unchanged",
        check_fn=lambda record: record.rules_fingerprint == record.current_rules_fingerprint,
    ),
)

# 每条规则失败时映射到的状态；缺省视为 abstain（显式映射，不隐式猜）。
RULE_FAILURE_STATUS: dict[str, PromotionStatus] = {
    "null_is_matched": "abstain",
    "candidate_declared": "abstain",
    "forward_min_periods": "shadow",
    "bonferroni_survives": "abstain",
    "ci_excludes_zero": "abstain",
    "rules_unchanged": "rejected",
}


def evaluate(record: EvidenceRecord) -> PromotionStatus:
    return evaluate_with_details(record).status


def evaluate_with_details(record: EvidenceRecord) -> EvidenceDecision:
    """Evaluate every rule and expose pending inference while forward is incomplete."""
    passed = {rule.name: bool(rule.check_fn(record)) for rule in PROMOTION_RULES}
    forward_ready = passed["forward_min_periods"]
    checks = {
        name: _check_state(name, ok, forward_ready)
        for name, ok in passed.items()
    }
    failed = tuple(name for name, state in checks.items() if state == "failed")
    if not passed["rules_unchanged"]:
        status: PromotionStatus = "rejected"
    elif not passed["null_is_matched"] or not passed["candidate_declared"]:
        status = "abstain"
    elif not forward_ready:
        status = "shadow"
    elif not passed["bonferroni_survives"] or not passed["ci_excludes_zero"]:
        status = "abstain"
    else:
        status = "promoted"
    return EvidenceDecision(status=status, checks=checks, failed_checks=failed)


def _check_state(name: str, passed: bool, forward_ready: bool) -> str:
    if name in {"bonferroni_survives", "ci_excludes_zero"} and not forward_ready:
        return "pending"
    return "passed" if passed else "failed"
