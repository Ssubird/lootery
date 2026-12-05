"""Declarative experiment catalog (改造计划 B5).

One ``ExperimentSpec`` per task kind — the single source for: the command to run,
whether the run gets a per-task output dir, its model-lifecycle tier, and which
registry hook records it. **Adding an experiment = add ONE spec here.** task_queue and
worker derive ``TASK_KINDS``, the output-dir whitelist, the tier map and the
registry-channel maps from this table, so no ``if task.kind == ...`` dispatch needs
editing (this replaces task_queue._build_command's 86-line if-elif chain).

Pure data — no webapp imports, no control flow. The thin interpreter is ``runner.py``.
Mirrors the declarative ``PIPELINE`` pattern already proven in
``scripts/run_full_refresh.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

LONG_REFRESH_TIMEOUT_SEC = 5400
ANALYSIS_REFRESH_TIMEOUT_SEC = LONG_REFRESH_TIMEOUT_SEC * 2


@dataclass(frozen=True)
class ExperimentSpec:
    """One task kind, fully declared (frozen — config object, not control flow)."""

    kind: str                       # unique task kind / experiment id
    title: str                      # human-readable label
    cmd: tuple[str, ...]            # base command; runner appends --output-dir when writes_runs_dir
    writes_runs_dir: bool = False   # → output_dir = RUNS_DIR/<task_id>, passed as --output-dir
    tier: str = ""                  # "T1".."T3" model-lifecycle clock; "" = no single-tier record
    register: str = ""              # ""|"retrain"|"derivative_refresh"|"lineage"
    channel: str = ""               # registry channel (retrain / lineage / derivative)
    expect: str = ""                # expected output filename (retrain hook validates + reads metrics)
    timeout_sec: int | None = None  # per-kind subprocess timeout; None → caller default
    enters_production: bool = True  # G6: native/legacy parallel sources must be False
    note: str = ""


CATALOG: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        kind="data_update",
        title="数据更新",
        cmd=("python", "scripts/run_data_update.py"),
        tier="T1",
        note="拉取最新开奖 + 重生成 daily pipeline",
    ),
    ExperimentSpec(
        kind="predict",
        title="今日推荐预测 (live GBM forecast)",
        cmd=("python", "scripts/run_live_gbm_forecast.py"),
        writes_runs_dir=True,
        tier="T1",
        register="lineage",
        channel="live_gbm_predict_run",
        note="live GBM forward 推理未开奖期，产 daily forecast 与 live forecast artifacts",
    ),
    ExperimentSpec(
        kind="retrain_verifier",
        title="ticket verifier 重训",
        cmd=("python", "scripts/run_ticket_verifier_retrain.py",
             "--history", "data/raw/keno8_history.json"),
        writes_runs_dir=True,
        tier="T2",
        register="retrain",
        channel="verifier_report",
        expect="ticket_verifier_report.json",
    ),
    ExperimentSpec(
        kind="derivative_refresh",
        title="T3 派生产物重拟合",
        cmd=("python", "scripts/run_derivative_refresh.py"),
        writes_runs_dir=True,
        tier="T3",
        register="derivative_refresh",
        channel="derivative_refresh",
        note="base_events→residual augmenter→xuan5 policy rows 全链；完成后 live GBM forecast 训练数据真正变化",
    ),
    ExperimentSpec(
        kind="refresh_mainline_derivatives",
        title="更新派生产物并刷新主线",
        cmd=("python", "scripts/run_mainline_derivative_refresh.py"),
        writes_runs_dir=True,
        tier="T3",
        register="lineage",
        channel="mainline_derivative_refresh_run",
        timeout_sec=LONG_REFRESH_TIMEOUT_SEC,
        note="T3 派生产物重拟合后立即跑 live GBM forecast，刷新首页主推",
    ),
    ExperimentSpec(
        kind="full_refresh",
        title="一键全更新",
        # ``--reuse-fresh-derivatives`` is the same fast path the analysis-page
        # variant already uses: when the derivative pointers already cover the
        # newest draw (i.e. no new period arrived), skip the derivative recompute
        # instead of spending ~140s on it. It cannot skip work that is needed —
        # data_update advances history first, so a genuinely new draw still forces
        # a recompute.
        cmd=("python", "scripts/run_full_refresh.py", "--reuse-fresh-derivatives"),
        writes_runs_dir=True,
        timeout_sec=LONG_REFRESH_TIMEOUT_SEC,  # 90 min, 含 backbone retrain 步骤
        register="lineage",
        channel="full_refresh_run",
        note="data→backbone→live GBM forecast→archive；T1/T2/T3 时钟由 _post_full_refresh 多层刷新",
    ),
    ExperimentSpec(
        kind="analysis_one_click_refresh",
        title="分析主线一键刷新",
        cmd=("python", "scripts/run_analysis_one_click_refresh.py", "--mode", "production_refresh"),
        writes_runs_dir=True,
        timeout_sec=ANALYSIS_REFRESH_TIMEOUT_SEC,
        register="lineage",
        channel="analysis_one_click_refresh_run",
        note="只刷新生产日报、live GBM forecast 与归档；研究证据使用独立刷新任务",
    ),
    ExperimentSpec(
        kind="analysis_refresh_with_model",
        title="更新方案并重训基模",
        cmd=("python", "scripts/run_analysis_one_click_refresh.py", "--mode", "production_refresh_with_model"),
        writes_runs_dir=True,
        timeout_sec=ANALYSIS_REFRESH_TIMEOUT_SEC,
        register="lineage",
        channel="analysis_one_click_refresh_run",
        note="与 analysis_one_click_refresh 相同的链，但额外重训并落盘 GBM verifier；"
             "重训会重置前向证据计数",
    ),
    ExperimentSpec(
        kind="analysis_research_refresh",
        title="更新主页研究证据",
        cmd=("python", "scripts/run_analysis_one_click_refresh.py", "--mode", "research_refresh"),
        writes_runs_dir=True,
        timeout_sec=ANALYSIS_REFRESH_TIMEOUT_SEC,
        register="lineage",
        channel="analysis_research_refresh_run",
        enters_production=False,
        note="刷新随机性审计和研究验证；不改变生产主推",
    ),
    ExperimentSpec(
        kind="init_registry",
        title="初始化 registry",
        cmd=("python", "scripts/init_registry.py"),
        tier="T1",
    ),
    ExperimentSpec(
        kind="reconcile",
        title="开奖对账",
        cmd=("python", "scripts/run_reconciliation.py", "--backfill"),
        note="补齐所有已归档+已开奖但未对账的期(自愈),写 reconciliation.{json,md}",
    ),
    ExperimentSpec(
        kind="multi_lottery_refresh",
        title="别的玩法回测刷新(双色球/大乐透等)",
        cmd=("python", "scripts/run_multi_lottery.py", "--window", "100"),
        timeout_sec=1800,
        register="lineage",
        channel="multi_lottery_run",
        enters_production=False,  # G6: 非快乐8 主推线，独立诚实回测档案
        note="6 彩种搏大奖/复式/胆拖/缩水回测 + 奖级命中分布 + 下一期预测留痕；整体期望负 ROI",
    ),
    ExperimentSpec(
        kind="forward_rule_refresh",
        title="强规则页面一键更新",
        cmd=("python", "scripts/run_forward_rule_refresh.py"),
        writes_runs_dir=True,
        timeout_sec=LONG_REFRESH_TIMEOUT_SEC,
        register="lineage",
        channel="forward_rule_refresh_run",
        enters_production=False,
        note="刷新数据后重跑 Stage140/144/145/154/162/163/164，用于规则流程固化页",
    ),
)

_BY_KIND: dict[str, ExperimentSpec] = {s.kind: s for s in CATALOG}


def spec_for(kind: str) -> ExperimentSpec | None:
    """Return the spec for a kind, or None if unknown."""
    return _BY_KIND.get(kind)


def kinds() -> frozenset[str]:
    """All registered task kinds (replaces the hand-maintained TASK_KINDS set)."""
    return frozenset(_BY_KIND)
