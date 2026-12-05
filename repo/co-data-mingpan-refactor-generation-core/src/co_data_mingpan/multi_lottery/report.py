"""Report generation for multi-lottery honest wheeling backtest.

Emits JSON + Markdown. Every ROI is shown against the theoretical house-edge EV
and carries the Stage75 max-of-N warning + null-gate verdict (改造计划 G5).

诚实披露 (硬性，不可删):
  - 顶部声明：号码 iid 不可预测，本工具不预测号码
  - 每个彩种返奖率/庄家边
  - 任何为正的 ROI（本批全为负）都标 max-of-N 选择偏差不显著
  - 浮动顶奖记 0 → ROI 是下界
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

HONEST_HEADER = (
    "本报告**不预测中奖号码**。所有中福彩/体彩彩种号码层均严格 iid（与快乐 8 同，"
    "本项目 27 项 OOS 检验全部 p>0.05），没有任何可利用的号码预测 edge。这里只是把"
    "**复式/胆拖/缩水这些确定性投注结构**在真实历史开奖上系统化回测，用 bootstrap + "
    "随机 null-gate 诚实暴露：**任何看起来为正的 ROI 都是 max-of-N 选择偏差 + 方差红利，"
    "整体期望仍是负 ROI（各彩种庄家边见下）。号码池由 recency 启发式选取，是声明式非预测——"
    "null-gate 就是用来证明它不带 edge。**"
)


def _clean_config(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in c.items() if not k.startswith("_")}


def build_payload(lottery_reports: Sequence[Mapping[str, Any]], *, generated_at: str) -> dict[str, Any]:
    return {
        "experiment": "multi_lottery_honest_wheeling",
        "generated_at": generated_at,
        "honest_disclosure": HONEST_HEADER,
        "lotteries": [
            {
                **{k: v for k, v in rep.items() if k != "configs"},
                "configs": [_clean_config(c) for c in rep["configs"]],
            }
            for rep in lottery_reports
        ],
    }


def write_reports(payload: Mapping[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "multi_lottery_report.json"
    md_path = output_dir / "multi_lottery_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")
    return json_path, md_path


def _ev_line(ev: Mapping[str, Any]) -> str:
    if "expected_roi" in ev:
        return f"随机单注期望 ROI（浮动顶奖记 0 → 下界）: **{ev['expected_roi']:+.1%}**"
    parts = [f"{mode} {v['expected_roi']:+.1%}" for mode, v in ev.items()]
    return "随机单注期望 ROI（各玩法，下界）: **" + " / ".join(parts) + "**"


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# 多彩种 · 诚实缩水/复式/胆拖系统化回测",
        "",
        f"- 生成时间: {payload['generated_at']}",
        "",
        "## ⚠️ 诚实声明（不可删）",
        "",
        f"> {payload['honest_disclosure']}",
        "",
    ]
    for rep in payload["lotteries"]:
        lines.extend(_lottery_section(rep))
    lines.extend(_footer(payload))
    return "\n".join(lines).rstrip() + "\n"


def _lottery_section(rep: Mapping[str, Any]) -> list[str]:
    lines = [
        f"## {rep['lottery_name']} ({rep['lottery']})",
        "",
        f"- 回测窗口: 最近 **{rep['window']}** 期真实开奖 · 倍数 {rep['multiplier']}x",
        f"- {rep['return_rate_note']}",
        f"- {_ev_line(rep['random_ticket_ev'])}",
        f"- 配置数 {rep['config_count']} · ROI>0 配置 **{rep['profitable_count']}** · "
        f"过随机 null-gate(p<0.05) **{rep['null_validated_count']}**",
        "",
        "| 玩法 | 模式 | 票/期 | 总投入 | 总返奖 | 净盈亏 | ROI | 中奖期 | bootP+ | nullP | 最大回撤 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in rep["configs"]:
        nullp = c.get("null_p_value")
        nullp_s = f"{nullp:.3f}" if isinstance(nullp, (int, float)) else "—"
        lines.append(
            f"| {c['play']} | {c['mode']} | {c['ticket_count_per_period']} | "
            f"{c['total_stake']:.0f} | {c['total_gross']:.0f} | {c['total_net']:+.0f} | "
            f"{c['roi']:+.2%} | {c['payout_periods']}/{c['period_count']} | "
            f"{c['bootstrap_p_roi_positive']:.2f} | {nullp_s} | {c['max_drawdown']:.0f} |"
        )
    lines.append("")
    lines.extend(_tier_distribution_block(rep))
    return lines


def _tier_distribution_block(rep: Mapping[str, Any]) -> list[str]:
    """搏大奖命中奖级分布: 每个有命中的玩法在窗口内累计摸到的各奖级注数。

    这是"搏大奖"回测的核心展示 —— 让用户看到某打法历史上到底摸到过几次高奖级
    (含浮动顶奖/一二等), 而不是只剩一个被庄家边压成负的 ROI 数字。
    """
    rows = [
        (c["play"], c["tier_distribution"])
        for c in rep["configs"]
        if c.get("tier_distribution")
    ]
    if not rows:
        return ["> 本窗口内所有玩法均未命中任何奖级(返奖率 < 53% 的常态)。", ""]
    lines = ["**搏大奖命中奖级分布(窗口内累计中奖注数,含浮动顶奖)**", ""]
    for play, dist in rows:
        parts = " · ".join(f"{tier}×{n}" for tier, n in sorted(dist.items(), key=lambda kv: -kv[1]))
        lines.append(f"- {play}: {parts}")
    lines.append("")
    return lines


def _footer(payload: Mapping[str, Any]) -> list[str]:
    lotteries = payload["lotteries"]
    total_profitable = sum(int(l["profitable_count"]) for l in lotteries)
    total_null_pass = sum(int(l["null_validated_count"]) for l in lotteries)
    if total_profitable == 0:
        profit_line = "- **ROI>0 配置数本批为 0** —— 这正是预期：返奖率 < 53%，长期必负。"
    else:
        profit_line = (
            f"- ⚠️ 本批有 **{total_profitable}** 个配置事后 ROI>0 —— 这是 max-of-N 选择偏差 + "
            "方差红利（Stage75 同理：p=0.64–0.96，剔除单期大奖多数净亏），**不要据此预期正收益**。"
        )
    if total_null_pass == 0:
        null_line = (
            "- `nullP` = 该配置 vs 200 次随机号码池 baseline 的 one-sided p-value；"
            "**本批全部 p≥0.05 = 与随机无异，缩水/复式结构只是方差红利不是 edge**。"
        )
    else:
        null_line = (
            f"- `nullP` = 该配置 vs 随机号码池的 one-sided p-value；本批有 **{total_null_pass}** 个 p<0.05，"
            "但**这只说明它比随机池『少亏』、ROI 仍为负**（不是盈利、更不是号码预测 edge）；"
            "单批显著在 max-of-N 下不可信（需独立期数复核 + Bonferroni）。"
        )
    return [
        "## 解读（与快乐 8 同一诚实口径）",
        "",
        profit_line,
        "- `bootP+` = paired bootstrap 1000 次中 ROI>0 的比例（真 ROI 为正的可信度）。",
        null_line,
        "- 浮动顶奖（双色球一/二等、七乐彩一/二/三等、3D 无浮动）保守记 0 → ROI 是**下界**；",
        "  即便偶中浮动大奖能拉高单期，长期 max-of-N 选择偏差下整体仍负（Stage75 同理）。",
        "- 号码池用 recency 选取，是**声明式非预测**：null-gate 证明它不带号码预测能力。",
        "- **不要据此预期正收益。** 这是娱乐性投注的成本/方差画像，不是盈利策略。",
    ]
