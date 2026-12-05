"""按来源线取号的共用原语：来源线定义、证据标签、逐线取号。

`annotated_pair`（两张选5票）与 `wheel_codes`（M 码复式）都从这里取号，
取号规则只有这一份：按线的先后顺序、在各线头部窗口内轮换、去掉杀号与已占用号，
取不满就抛错，绝不补齐。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from co_data_mingpan.evaluation import run_guard

#: run_guard 注册表里查不到的线，在这里给出本仓实测口径。
UNREGISTERED_LANE_NOTES: Mapping[str, str] = {
    "fusion_line": (
        "未进证伪清单，但也测不出 edge：覆盖率 lift=1.02 p=0.747；"
        "stage123 修掉 combine_scores 未归一化后才不再塌缩成命盘线"
    ),
    "mingpan_line": "hit5_study 已证伪单独使用；此处仅作号码来源标注",
    "data_line": "codex 档案缺失时走 native recency+frequency 自给，无独立 OOS 证据",
    "residual_attention_reference": "残差注意力参考线，无独立 OOS 显著性证据",
    "negative_pool": (
        "唯一方向性证据支持的线，且方向是**排除**：120 期 holdout 命中 1.292 vs "
        "随机 1.500，z=-2.223 p=0.0131；stage81 240 期 z=-3.14 p=0.0008"
    ),
    "live_gbm_pool": (
        "Stage74 的 z+9σ 已溯源为 2026-05-12 事后档案污染；"
        "干净区间（>2026098）近 124 期 z=-0.05，无前向 edge"
    ),
    "user_pick": (
        "用户自选号，无任何 OOS 证据；纳入产物只为可追溯，"
        "不代表本仓认为它有预测力（选5 每号被开出概率恒 20/80）"
    ),
}


@dataclass(frozen=True)
class SourceLane:
    """一条号码来源线：名字、展示名、已排序候选、取几个、换一批在前多少名里转。"""

    name: str
    label: str
    ranked: tuple[int, ...]
    quota: int
    window: int


@dataclass(frozen=True)
class LaneEvidence:
    lane: str
    verdict: str
    detail: str


@dataclass(frozen=True)
class AnnotatedNumber:
    number: int
    lane: str
    lane_rank: int
    shifted_from: int | None = None


@dataclass(frozen=True)
class _DrawContext:
    """单条线取号时的现场：已封锁的号、已占用的号（含间距晕圈）、轮换位移、间距。"""

    blocked: frozenset[int]
    taken: frozenset[int]
    offset: int
    spacing: int


@dataclass(frozen=True)
class DrawSpec:
    """一次取号的全部参数。``spacing``>0 时，取中一个号会连带封掉它两侧 spacing 个号。"""

    target: int
    blocked: frozenset[int] = frozenset()
    offset: int = 0
    spacing: int = 0


def lane_evidence(lanes: Sequence[SourceLane]) -> tuple[LaneEvidence, ...]:
    report = run_guard.check_signals([lane.name for lane in lanes], context="annotated_pair")
    falsified = dict(report.hits)
    return tuple(_evidence_for(lane, falsified.get(lane.name)) for lane in lanes)


def _evidence_for(lane: SourceLane, record: run_guard.FalsifiedRecord | None) -> LaneEvidence:
    if record is not None:
        return LaneEvidence(
            lane=lane.name,
            verdict="已证伪",
            detail=f"{record.family} ({record.stage}) — {record.evidence}",
        )
    note = UNREGISTERED_LANE_NOTES.get(lane.name)
    if note is None:
        raise KeyError(
            f"来源线 '{lane.name}' 既不在 run_guard 注册表里，也没有实测口径备注；"
            "拒绝产出无证据标签的票"
        )
    return LaneEvidence(lane=lane.name, verdict="未证伪但无 edge", detail=note)


def validate_lanes(lanes: Sequence[SourceLane], target: int) -> None:
    if not lanes:
        raise ValueError("没有任何来源线，无法出票")
    total = sum(lane.quota for lane in lanes)
    if total < target:
        raise ValueError(f"各线 quota 合计 {total} < {target}，凑不满")


def halo(numbers: Iterable[int], spacing: int) -> frozenset[int]:
    """号码集合连同两侧 ``spacing`` 个位置。spacing=0 时就是集合本身。"""
    return frozenset(
        number + step
        for number in numbers
        for step in range(-spacing, spacing + 1)
    )


def draw_from_lanes(lanes: Sequence[SourceLane], spec: DrawSpec) -> tuple[AnnotatedNumber, ...]:
    """按线序取满 ``spec.target`` 个号；某条线头部不够就抛错，不跨线补齐。"""
    picks: list[AnnotatedNumber] = []
    for lane in lanes:
        room = spec.target - len(picks)
        if room <= 0:
            break
        context = _DrawContext(
            blocked=spec.blocked,
            taken=halo((item.number for item in picks), spec.spacing),
            offset=spec.offset,
            spacing=spec.spacing,
        )
        picks.extend(_lane_picks(lane, context, min(lane.quota, room)))
    return tuple(picks)


def _lane_picks(
    lane: SourceLane, context: _DrawContext, limit: int
) -> tuple[AnnotatedNumber, ...]:
    head = lane.ranked[: lane.window]
    if len(head) < limit:
        raise ValueError(
            f"来源线 '{lane.name}' 头部窗口只有 {len(head)} 个号，取不出 {limit} 个"
        )
    start = context.offset % len(head)
    rotated = head[start:] + head[:start]
    unavailable = set(context.blocked | context.taken)
    out: list[AnnotatedNumber] = []
    for number in rotated:
        if number in unavailable:
            continue
        out.append(
            AnnotatedNumber(
                number=number, lane=lane.name, lane_rank=lane.ranked.index(number) + 1
            )
        )
        unavailable |= halo((number,), context.spacing)
        if len(out) >= limit:
            break
    if len(out) < limit:
        raise ValueError(
            f"来源线 '{lane.name}' 头部 {lane.window} 名里去掉杀号、重复与间距约束后只剩 "
            f"{len(out)} 个可用号，需要 {limit} 个；请放大 window 或放宽杀号/间距"
        )
    return tuple(out)
