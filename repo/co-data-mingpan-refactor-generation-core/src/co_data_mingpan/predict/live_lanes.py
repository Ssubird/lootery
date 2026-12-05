"""把线上产物装配成 ``SourceLane`` 列表：冷号线 / 融合线 / 残差线 / 杀号线 / 用户自选。

两个出票脚本（两张选5票、M 码复式）共用这一份装配逻辑，路径由调用方注入。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from co_data_mingpan.config import load_config
from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.predict.lane_draw import SourceLane
from co_data_mingpan.sources import negative_pool
from co_data_mingpan.sources.source_set import build_source_set

COLD_WINDOW = 50
LANE_HEAD_WINDOW = 20
COLD_LANE = f"cold{COLD_WINDOW}"
USER_LANE = "user_pick"
KILL_LANE = "negative_pool"
MODEL_LANES = ("fusion_line", "residual_attention_reference")

LANE_LABELS: Mapping[str, str] = {
    COLD_LANE: f"冷号线 近{COLD_WINDOW}期最少出",
    "fusion_line": "融合线",
    "residual_attention_reference": "残差线",
    KILL_LANE: "杀号线（反方向用法）",
    USER_LANE: "你自己选的号",
}


@dataclass(frozen=True)
class LiveLaneRequest:
    """``quotas`` 决定每条线出几个号；``user_picks`` 排最前，保证一定进池。"""

    live_forecast: Path
    quotas: Mapping[str, int]
    kill_as_lane: bool = False
    user_picks: tuple[int, ...] = ()


@dataclass(frozen=True)
class LiveLanes:
    period: str
    lanes: tuple[SourceLane, ...]
    blocked: tuple[int, ...]

    @property
    def labels(self) -> dict[str, str]:
        return {lane.name: LANE_LABELS.get(lane.name, lane.name) for lane in self.lanes}


def lane_quotas(codes_needed: int, user_picks: int) -> dict[str, int]:
    """自选号先占坑，剩下的在冷号/融合/残差三线上尽量平摊，余数给靠前的线。"""
    remaining = codes_needed - user_picks
    if remaining < 0:
        raise ValueError(f"自选 {user_picks} 个号已超过要出的 {codes_needed} 个号")
    names = (COLD_LANE, *MODEL_LANES)
    base, extra = divmod(remaining, len(names))
    return {name: base + (1 if index < extra else 0) for index, name in enumerate(names)}


def cold_ranking(history: Path, window: int) -> tuple[int, ...]:
    """近 window 期出现次数升序（并列按号码升序），全 80 号。"""
    rows = json.loads(history.read_text(encoding="utf-8"))[:window]
    counts = Counter(number for row in rows for number in row["numbers"])
    return tuple(sorted(KENO8_NUMBERS, key=lambda n: (counts.get(n, 0), n)))


def build_live_lanes(request: LiveLaneRequest) -> LiveLanes:
    config = load_config()
    period, blocked = negative_pool.compute_from_live(request.live_forecast)
    ranked = _ranked_by_lane(config)
    lanes = [
        SourceLane(
            name=name,
            label=LANE_LABELS[name],
            ranked=ranked[name],
            quota=request.quotas[name],
            window=LANE_HEAD_WINDOW,
        )
        for name in (COLD_LANE, *MODEL_LANES)
        if request.quotas.get(name)
    ]
    lanes = [*_user_lane(request.user_picks), *lanes]
    if not request.kill_as_lane:
        return LiveLanes(period=period, lanes=tuple(lanes), blocked=tuple(blocked))
    # 杀号线排在模型线之前，否则前面几条先填满码数，它一个号都进不去。
    kill = SourceLane(
        name=KILL_LANE,
        label=LANE_LABELS[KILL_LANE],
        ranked=tuple(blocked),
        quota=1,
        window=len(blocked),
    )
    head = len(request.user_picks) and 1
    return LiveLanes(
        period=period, lanes=(*lanes[:head], kill, *lanes[head:]), blocked=()
    )


def _ranked_by_lane(config: object) -> dict[str, tuple[int, ...]]:
    by_name = {source.name: source for source in build_source_set(config).current}
    ranked = {COLD_LANE: cold_ranking(config.paths.raw_history, COLD_WINDOW)}
    ranked.update({name: tuple(by_name[name].ranked_numbers) for name in MODEL_LANES})
    return ranked


def _user_lane(picks: tuple[int, ...]) -> tuple[SourceLane, ...]:
    if not picks:
        return ()
    if len(set(picks)) != len(picks):
        raise ValueError(f"自选号有重复：{picks}")
    return (
        SourceLane(
            name=USER_LANE,
            label=LANE_LABELS[USER_LANE],
            ranked=tuple(picks),
            quota=len(picks),
            window=len(picks),
        ),
    )
