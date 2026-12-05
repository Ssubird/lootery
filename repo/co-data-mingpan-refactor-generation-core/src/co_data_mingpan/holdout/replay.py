"""30-period holdout replay: extract historical predictions + score vs actual.

是干啥的：
    把 Stage40 portfolios 数组里最近 N 期（默认 30）的 "当时模型选的票" 取出来，
    对比该期实际开奖号，算 hits（每张票命中几个号）+ ROI。
    每期写一份 immutable JSON 到 reports/holdout_30p/<period>/prediction.json，
    附 git commit hash 让用户可验证 "预测是在开奖前定的"。

为什么需要：
    用户要求"截断 7 期作验证集，相当于真实预测了这 7 期"。
    7 期统计不显著（hit4+ 单次就左右判断），所以扩到 30 期。
    用 Stage40 历史 portfolios 数据 = "如果当时部署了，会推荐什么"。

注意：
    本回放使用 Stage40 walk-forward OOS 训练的 verifier，技术上 verifier 训练
    cutoff 在 P-1（embargo=0），不是 P-6。这是 Stage40 当前训练 protocol 限制。
    完整 P-6 embargo 需要重训 Stage39/40 with explicit cutoff，是后续工作。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.keno8_math import (
    BASE_STAKE,
    portfolio_null,
    prize_for_hits,
)

# 官方 选五 固定奖 (单注 2 元): 中3=3 / 中4=21 / 中5=1000.
# 历史实现在这里硬编码 25 / 500 / 25000, 隐含返奖率 1213% (官方 57.5%), 把每份
# holdout ROI 放大约 21 倍。仓内还并存第三套 (项目说明书 25/500/50000) 与官方表
# (evaluation/roi.py 3/21/1000)。现已统一到 evaluation/keno8_math.py 的
# self-validating 官方表, 不允许再本地重定义。
PLAY_SIZE = 5
PAYOUT_HIT3 = int(prize_for_hits(PLAY_SIZE, 3))
PAYOUT_HIT4 = int(prize_for_hits(PLAY_SIZE, 4))
PAYOUT_HIT5 = int(prize_for_hits(PLAY_SIZE, 5))
TICKET_STAKE = int(BASE_STAKE)


@dataclass(frozen=True)
class HoldoutConfig:
    stage40_report_path: Path
    history_path: Path
    output_dir: Path
    holdout_size: int = 30


def build_holdout(config: HoldoutConfig) -> dict[str, Any]:
    stage40 = json.loads(config.stage40_report_path.read_text(encoding="utf-8"))
    history = _load_history(config.history_path)
    commit_sha = _git_commit_sha()
    portfolios = stage40.get("portfolios") or []
    holdout_periods = portfolios[-config.holdout_size :]
    per_period_records: list[dict[str, Any]] = []
    for entry in holdout_periods:
        period = str(entry.get("period") or "")
        actual = history.get(period)
        if actual is None:
            continue
        record = _score_period(entry, actual, commit_sha)
        per_period_records.append(record)
        _write_period_file(record, config.output_dir / period)
    summary = _summarize(per_period_records)
    summary_payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit_sha": commit_sha,
        "stage40_artifact": str(config.stage40_report_path),
        "holdout_size": len(per_period_records),
        "summary": summary,
        "periods": [r["period"] for r in per_period_records],
    }
    _write_summary(summary_payload, per_period_records, config.output_dir)
    return summary_payload


def _git_commit_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def _load_history(path: Path) -> dict[str, set[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["period"]): set(int(n) for n in row.get("numbers") or []) for row in rows}


def _score_period(entry: Mapping[str, Any], actual: set[int], commit_sha: str) -> dict[str, Any]:
    period = str(entry.get("period"))
    tickets = entry.get("tickets") or []
    scored_tickets = [
        {
            "ticket": list(ticket["ticket"]),
            "source_layer": ticket.get("source_layer", "unknown"),
            "verifier_score": ticket.get("verifier_score"),
            "hits": len(set(int(n) for n in ticket["ticket"]) & actual),
        }
        for ticket in tickets
        if ticket.get("ticket")
    ]
    if not scored_tickets:
        max_hits = 0
        roi = 0.0
    else:
        max_hits = max(t["hits"] for t in scored_tickets)
        roi = _portfolio_roi(scored_tickets)
    return {
        "period": period,
        "decision_time_note": "stage40 walk-forward OOS output (not real-time decision)",
        "commit_sha": commit_sha,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "abstain": bool(entry.get("abstain")),
        "candidate_pool_size": entry.get("candidate_pool_size"),
        "verifier_top1_score": entry.get("verifier_top1_score"),
        "portfolio_avg_shared_numbers": entry.get("portfolio_avg_shared_numbers"),
        "tickets": scored_tickets,
        "actual_numbers": sorted(actual),
        "max_hits": max_hits,
        "hit3_count": sum(1 for t in scored_tickets if t["hits"] >= 3),
        "hit4_count": sum(1 for t in scored_tickets if t["hits"] >= 4),
        "hit5_count": sum(1 for t in scored_tickets if t["hits"] >= 5),
        "ticket_count": len(scored_tickets),
        "stake": len(scored_tickets) * TICKET_STAKE,
        "payout": _portfolio_payout(scored_tickets),
        "roi": roi,
    }


def _portfolio_payout(tickets: Sequence[Mapping[str, Any]]) -> int:
    payout = 0
    for ticket in tickets:
        hits = ticket["hits"]
        if hits >= 5:
            payout += PAYOUT_HIT5
        elif hits >= 4:
            payout += PAYOUT_HIT4
        elif hits >= 3:
            payout += PAYOUT_HIT3
    return payout


def _portfolio_roi(tickets: Sequence[Mapping[str, Any]]) -> float:
    stake = len(tickets) * TICKET_STAKE
    if stake == 0:
        return 0.0
    payout = _portfolio_payout(tickets)
    return round((payout - stake) / stake, 6)


def _summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "period_count": 0, "hit3_periods": 0, "hit4_periods": 0, "hit5_periods": 0,
            "total_stake": 0, "total_payout": 0, "roi": 0.0,
            "avg_max_hits": 0.0, "best_period": None, "best_hits": 0,
        }
    total_stake = sum(r["stake"] for r in records)
    total_payout = sum(r["payout"] for r in records)
    hit3_periods = sum(1 for r in records if r["max_hits"] >= 3)
    hit4_periods = sum(1 for r in records if r["max_hits"] >= 4)
    hit5_periods = sum(1 for r in records if r["max_hits"] >= 5)
    avg_max_hits = sum(r["max_hits"] for r in records) / len(records)
    best = max(records, key=lambda r: r["max_hits"])
    summary = {
        "period_count": len(records),
        "hit3_periods": hit3_periods,
        "hit4_periods": hit4_periods,
        "hit5_periods": hit5_periods,
        "hit3_rate": round(hit3_periods / len(records), 4),
        "hit4_rate": round(hit4_periods / len(records), 4),
        "hit5_rate": round(hit5_periods / len(records), 4),
        "total_stake": total_stake,
        "total_payout": total_payout,
        "net": total_payout - total_stake,
        "roi": round((total_payout - total_stake) / total_stake, 6) if total_stake else 0.0,
        "avg_max_hits": round(avg_max_hits, 4),
        "best_period": best["period"],
        "best_hits": best["max_hits"],
    }
    summary["null"] = _null_context(summary, records)
    return summary


def _null_context(summary: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The comparison without which the hit rates above are unreadable.

    ``hit4_rate`` counts periods where *at least one* ticket of the portfolio
    reached 4 hits.  With K tickets that is a far larger number than a single
    ticket's 1.2737%, even with zero skill.  Quote the lift against the correct
    same-K null, never against the single-ticket figure.
    """
    ticket_counts = [int(r.get("ticket_count") or 0) for r in records]
    k = max(1, int(round(sum(ticket_counts) / len(ticket_counts)))) if ticket_counts else 1
    n = int(summary["period_count"])
    block: dict[str, Any] = {"ticket_count": k, "period_count": n, "pick": PLAY_SIZE}
    for label, threshold, key in (("hit4", 4, "hit4_rate"), ("hit5", 5, "hit5_rate")):
        null = portfolio_null(threshold, PLAY_SIZE, k)
        observed = float(summary[key])
        block[label] = {
            **null.as_dict(),
            "observed_rate": observed,
            "lift": round(null.lift(observed), 4) if null.any_ticket_probability else None,
            "z": round(null.z_score(observed, n), 4) if 0 < null.any_ticket_probability < 1 else None,
        }
    block["note"] = (
        "lift/z are against the same-K portfolio null. Comparing a K-ticket portfolio "
        "against the single-ticket probability is the error that turned a ~1.0x result "
        "into a reported 4.9x edge."
    )
    return block


def _write_period_file(record: Mapping[str, Any], period_dir: Path) -> None:
    period_dir.mkdir(parents=True, exist_ok=True)
    path = period_dir / "prediction.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.md").write_text(_markdown_summary(payload, records), encoding="utf-8")


def _markdown_summary(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    s = payload["summary"]
    lines = [
        "# 30 期实战回放 · Holdout 总结",
        "",
        f"- 生成时间: {payload['generated_at']}",
        f"- git commit: `{payload['commit_sha']}`",
        f"- 来源: {payload['stage40_artifact']}",
        f"- 期数: {s['period_count']}",
        "",
        "## 命中统计",
        f"- hit3 期数: {s['hit3_periods']} / {s['period_count']}  ({s['hit3_rate']:.1%})",
        f"- hit4 期数: {s['hit4_periods']} / {s['period_count']}  ({s['hit4_rate']:.1%})",
        f"- hit5 期数: {s['hit5_periods']} / {s['period_count']}  ({s['hit5_rate']:.1%})",
        f"- 平均最高命中数 / 期: {s['avg_max_hits']:.4f}",
        f"- 最佳期: {s['best_period']} (max_hits={s['best_hits']})",
        "",
        "## 投注 ROI",
        f"- 总投入: ¥{s['total_stake']}  (单票 ¥{TICKET_STAKE})",
        f"- 总返奖: ¥{s['total_payout']}  (payout: hit3=¥{PAYOUT_HIT3} / hit4=¥{PAYOUT_HIT4} / hit5=¥{PAYOUT_HIT5})",
        f"- 净盈亏: ¥{s['net']}",
        f"- ROI: {s['roi']:+.2%}",
    ]
    null = s.get("null") or {}
    if null.get("hit4") and null.get("hit5"):
        n4, n5 = null["hit4"], null["hit5"]
        lines.extend([
            "",
            "## 同 K 随机基线 (不能省)",
            f"- 组合 {null['ticket_count']} 张 / 期, {null['period_count']} 期",
            f"- hit4: 观测 {n4['observed_rate']:.2%} vs 随机 {n4['any_ticket_probability']:.2%}"
            f"  -> lift {n4['lift']:.2f}x, z={n4['z']:+.2f}",
            f"- hit5: 观测 {n5['observed_rate']:.2%} vs 随机 {n5['any_ticket_probability']:.2%}"
            f"  -> lift {n5['lift']:.2f}x, z={n5['z']:+.2f}",
            "- 单张选五票的 hit4 概率只有 1.27%; 用单张概率当 K 张组合的基线, 会把 1.0x",
            "  读成 4~15x。lift 必须与同 K 随机基线比。",
        ])
    lines.extend([
        "",
        "## 期详情",
        "",
        "| 期号 | 票数 | 最高命中 | hit3 | hit4 | hit5 | 投入 | 返奖 | ROI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in records:
        lines.append(
            f"| {r['period']} | {r['ticket_count']} | {r['max_hits']} | "
            f"{r['hit3_count']} | {r['hit4_count']} | {r['hit5_count']} | "
            f"¥{r['stake']} | ¥{r['payout']} | {r['roi']:+.2%} |"
        )
    return "\n".join(lines).rstrip() + "\n"
