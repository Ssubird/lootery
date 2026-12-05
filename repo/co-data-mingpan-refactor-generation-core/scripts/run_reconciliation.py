#!/usr/bin/env python3
"""Reconcile archived predictions against actual draw outcome.

Reads:
  - data/raw/keno8_history.json (actual draw for <period>)
  - reports/archive/<period>/daily_forecast.json + live_forecast.json + generation.json
    (validated current live GBM forecast generation)
  - reports/archive/<period>/heuristic_live_forecast.json
  - explicit legacy stage52_decision.json / stage40_daily_decision.json archives
  - reports/archive/<period>/daily_prediction_report.json (line pick5/pool12)
  - reports/archive/<period>/residual_attention_model.json (residual pick5/pool12)
  - archived/global Stage140 and Stage166 forward-rule outputs when target matches
  - reports/archive/<period>/stage57_forward.json (wheeling recommendations)
  - reports/archive/<period>/stage50_report.json (buy strategy top configs)
  - data/user_purchases/<period>.json (optional user tickets)

Writes:
  - reports/archive/<period>/reconciliation.json
  - reports/archive/<period>/reconciliation.md
  - reports/reconciliation_log.jsonl (one summary line per period)

CLI:
  python scripts/run_reconciliation.py --period 2026136
  python scripts/run_reconciliation.py --period 2026136 --auto-latest
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import PAYOUT_TABLES
from co_data_mingpan.reconciliation.artifact_hits import (
    PredictionArtifactConfig,
    build_prediction_artifacts,
)
from co_data_mingpan.reconciliation.live_gbm import reconcile_live_gbm_forecast


HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
ARCHIVE_DIR = ROOT / "reports" / "archive"
USER_PURCHASES_DIR = ROOT / "data" / "user_purchases"
LOG_PATH = ROOT / "reports" / "reconciliation_log.jsonl"


class LineHitSpec(NamedTuple):
    key: str
    block: dict[str, Any]
    actual: set[int]
    target_period: str


def load_actual(period: str) -> set[int]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    for row in rows:
        if str(row.get("period")) == str(period):
            return set(int(n) for n in row["numbers"])
    raise ValueError(f"period {period} not found in {HISTORY_PATH}")


def hit_count(ticket: list[int], actual: set[int]) -> int:
    return sum(1 for n in ticket if n in actual)


def fixed_prize(play: str, hits: int, multiplier: int = 1) -> float:
    table = PAYOUT_TABLES.get(play, {})
    return float(table.get(hits, 0.0) * multiplier)


def reconcile_stage57(archive_period: Path, actual: set[int]) -> dict[str, Any]:
    path = archive_period / "stage57_forward.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data.get("recommendations", [])
    rows = []
    for rec in recs:
        tickets = rec.get("tickets") or []
        play = rec.get("play", "")
        prize_per_unit = 0.0
        hit_distribution: dict[int, int] = {}
        for ticket in tickets:
            hits = hit_count(list(ticket), actual)
            hit_distribution[hits] = hit_distribution.get(hits, 0) + 1
            prize_per_unit += fixed_prize(play, hits)
        stake_rmb = rec.get("stake_rmb") or (len(tickets) * 2.0)
        rows.append({
            "label": rec.get("label"),
            "play": play,
            "mode": rec.get("mode"),
            "bet_count": rec.get("bet_count", len(tickets)),
            "stake_rmb": stake_rmb,
            "actual_payout_rmb": prize_per_unit,
            "actual_net_rmb": prize_per_unit - stake_rmb,
            "actual_roi": (prize_per_unit / stake_rmb - 1.0) if stake_rmb else 0.0,
            "hit_distribution": {str(k): v for k, v in sorted(hit_distribution.items(), reverse=True)},
            "backtest_roi_30p": rec.get("stage57_roi"),
        })
    return {"available": True, "target_period": data.get("target_period"), "recommendations": rows}


def reconcile_fusion_lines(archive_period: Path, actual: set[int]) -> dict[str, Any]:
    """Hit-count reconciliation for the four prediction LINES (命盘/数据/融合/残差).

    Records ONLY pick5/pool12 hit counts per line — never ROI, ranking, or any
    "which line is more accurate" verdict. 快乐8 号码层 iid 不可预测,这些命中数仅供
    诚实留痕,不得反过来当"某线更准"的卖点(改造计划 ③ / G1·G5)。

    Reads archived snapshots (daily three_lines + residual current block); each line's
    pool/pick is tagged with its own target_period so a stale block is flagged, not
    silently scored against the wrong draw (G8)."""
    lines: list[dict[str, Any]] = []

    daily_path = archive_period / "daily_prediction_report.json"
    if daily_path.exists():
        daily = json.loads(daily_path.read_text(encoding="utf-8"))
        target = str((daily.get("target") or {}).get("period") or "")
        for line in daily.get("three_lines", []) or []:
            lines.append(_line_hits(LineHitSpec(line.get("key", "?"), line, actual, target)))

    residual_path = archive_period / "residual_attention_model.json"
    if residual_path.exists():
        residual = json.loads(residual_path.read_text(encoding="utf-8"))
        current = residual.get("current") or {}
        lines.append(
            _line_hits(LineHitSpec("residual", current, actual, str(current.get("target_period") or "")))
        )

    if not lines:
        return {"available": False}
    return {"available": True, "lines": lines}


def _line_hits(spec: LineHitSpec) -> dict[str, Any]:
    pick5 = list(spec.block.get("pick5") or [])
    pool12 = list(spec.block.get("pool12") or [])
    return {
        "line": spec.key,
        "target_period": spec.target_period,
        "pick5": pick5,
        "pick5_hits": hit_count(pick5, spec.actual),
        "pool12": pool12,
        "pool12_hits": hit_count(pool12, spec.actual),
    }


def reconcile_stage50(archive_period: Path) -> dict[str, Any]:
    """Stage50 is policy-level (no forward tickets selected), so we only echo historical
    top configs and the source freshness — no ticket-level reconciliation here."""
    path = archive_period / "stage50_report.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "source_info": data.get("source_info"),
        "historical_top5": [
            {
                "source": r.get("source"),
                "play": r.get("play"),
                "mode": r.get("mode"),
                "multiplier": r.get("multiplier"),
                "roi": r.get("roi"),
                "hit_periods": r.get("hit_periods"),
                "period_count": r.get("period_count"),
                "total_net": r.get("total_net"),
            }
            for r in (data.get("historical_top") or [])[:5]
        ],
    }


def reconcile_user(period: str, actual: set[int]) -> dict[str, Any]:
    path = USER_PURCHASES_DIR / f"{period}.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    purchases = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    total_stake = 0.0
    total_payout = 0.0
    for purchase in purchases:
        ticket = list(purchase.get("ticket") or [])
        play = purchase.get("play", "xuan5")
        multiplier = int(purchase.get("multiplier", 1))
        stake = float(purchase.get("stake", 2.0 * multiplier))
        hits = hit_count(ticket, actual)
        payout = fixed_prize(play, hits, multiplier)
        rows.append({
            "ticket": ticket,
            "play": play,
            "multiplier": multiplier,
            "stake": stake,
            "hits": hits,
            "payout": payout,
            "net": payout - stake,
        })
        total_stake += stake
        total_payout += payout
    return {
        "available": True,
        "tickets": rows,
        "total_stake": total_stake,
        "total_payout": total_payout,
        "total_net": total_payout - total_stake,
        "roi": (total_payout / total_stake - 1.0) if total_stake else 0.0,
    }


def build_summary(period: str) -> dict[str, Any]:
    actual = load_actual(period)
    archive_period = ARCHIVE_DIR / period
    if not archive_period.exists():
        raise FileNotFoundError(f"archive dir missing: {archive_period}")
    artifact_config = PredictionArtifactConfig(
        period=period,
        archive_period=archive_period,
        actual_numbers=frozenset(actual),
        root=ROOT,
    )
    return {
        "period": period,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "actual_numbers": sorted(actual),
        "prediction_artifacts": build_prediction_artifacts(artifact_config),
        "live_gbm_forecast": reconcile_live_gbm_forecast(
            archive_period,
            actual,
            expected_period=period,
        ),
        "stage57": reconcile_stage57(archive_period, actual),
        "stage50": reconcile_stage50(archive_period),
        "fusion_lines": reconcile_fusion_lines(archive_period, actual),
        "user_purchases": reconcile_user(period, actual),
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [f"# 对账报告 — 期号 {summary['period']}", ""]
    lines.append(f"- 生成时间：{summary['generated_at']}")
    lines.append(f"- 实际开奖号：`{summary['actual_numbers']}`")
    lines.append("")

    lines.extend(_prediction_artifact_markdown(summary.get("prediction_artifacts") or {}))

    live_gbm = summary["live_gbm_forecast"]
    if live_gbm.get("available"):
        lines.append(f"## live GBM forecast（target {live_gbm.get('target_period')}）")
        lines.append("")
        lines.append(
            f"- artifact schema: `{live_gbm.get('artifact_schema')}`"
            f"，source: `{live_gbm.get('source_artifact')}`"
        )
        if live_gbm.get("abstain"):
            lines.append(f"- production abstain: `{live_gbm.get('abstain_reason') or 'unspecified'}`")
        lines.append("")
        lines.append("| # | ticket | 命中 | xuan5 单倍奖金 | source_layer |")
        lines.append("|---|---|---|---|---|")
        for i, row in enumerate(live_gbm["main"], 1):
            lines.append(f"| 主#{i} | `{row['ticket']}` | **{row['hits']}** | {row['xuan5_prize_per_unit']:.0f} 元 | {row.get('source_layer')} |")
        for i, row in enumerate(live_gbm["exploration"], 1):
            lines.append(f"| E#{i} | `{row['ticket']}` | **{row['hits']}** | {row['xuan5_prize_per_unit']:.0f} 元 | exploration |")
        lines.append("")

    stage57 = summary["stage57"]
    if stage57.get("available"):
        lines.append(f"## Stage57 缩水/复式/胆拖 forward（target {stage57.get('target_period')}）")
        lines.append("")
        lines.append("| # | 玩法 | 模式 | 注数 | 花费 | 实际返奖 | 净盈亏 | 实际ROI | 命中分布 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for i, row in enumerate(stage57["recommendations"], 1):
            lines.append(
                f"| {i} | {row['play']} | {row['mode']} | {row['bet_count']} | "
                f"{row['stake_rmb']:.0f} 元 | {row['actual_payout_rmb']:.0f} 元 | "
                f"{row['actual_net_rmb']:+.0f} 元 | {row['actual_roi']:+.3f} | "
                f"{row['hit_distribution']} |"
            )
        lines.append("")

    fusion = summary.get("fusion_lines", {})
    if fusion.get("available"):
        lines.append("## 四线命中（命盘/数据/融合/残差 · 仅留痕）")
        lines.append("")
        lines.append("> 仅记录命中数供事后核对。快乐8 号码层 iid 不可预测，**命中数不代表某线更准**，请勿据此挑线下注（庄家边约 −50%，整体负期望）。")
        lines.append("")
        lines.append("| 线 | target | pick5 | pick5命中 | pool12命中/12 |")
        lines.append("|---|---|---|---|---|")
        for row in fusion["lines"]:
            lines.append(
                f"| {row['line']} | {row['target_period'] or '?'} | `{row['pick5']}` | "
                f"**{row['pick5_hits']}**/5 | {row['pool12_hits']}/12 |"
            )
        lines.append("")

    user = summary["user_purchases"]
    if user.get("available"):
        lines.append("## 用户购票")
        lines.append("")
        lines.append("| # | ticket | 玩法 | 倍数 | 花费 | 命中 | 返奖 | 净 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for i, row in enumerate(user["tickets"], 1):
            lines.append(
                f"| {i} | `{row['ticket']}` | {row['play']} | {row['multiplier']}x | "
                f"{row['stake']:.0f} 元 | {row['hits']} | {row['payout']:.0f} 元 | {row['net']:+.0f} 元 |"
            )
        lines.append("")
        lines.append(f"**合计**：投注 {user['total_stake']:.0f} 元，返奖 {user['total_payout']:.0f} 元，净 {user['total_net']:+.0f} 元，ROI {user['roi']:+.3f}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _prediction_artifact_markdown(artifacts: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if artifacts.get("available"):
        best = artifacts.get("best") or {}
        lines.append("## 统一预测命中榜（所有已登记预测票）")
        lines.append("")
        lines.append(
            f"- 最佳：**{best.get('hits', 0)}**/{best.get('size', '?')} "
            f"`{_ticket_text(best.get('ticket') or [])}` · "
            f"{best.get('source')}/{best.get('bucket')} · {best.get('label')}"
        )
        lines.append(f"- rows={artifacts.get('row_count', 0)}，ge4={artifacts.get('ge4_count', 0)}")
        lines.append("")
        lines.append("| # | source | bucket | label | ticket | 命中 | 命中号 | artifact |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for index, row in enumerate(artifacts.get("rows") or [], 1):
            lines.append(
                f"| {index} | {row.get('source')} | {row.get('bucket')} | {row.get('label')} | "
                f"`{_ticket_text(row.get('ticket') or [])}` | **{row.get('hits')}**/{row.get('size')} | "
                f"`{_ticket_text(row.get('hit_numbers') or [])}` | `{row.get('artifact')}` |"
            )
        lines.append("")
    if artifacts.get("skipped"):
        lines.append("### 未纳入对账的预测产物")
        lines.append("")
        lines.append("| source | artifact | reason | target | period |")
        lines.append("|---|---|---|---|---|")
        for row in artifacts.get("skipped") or []:
            lines.append(
                f"| {row.get('source')} | `{row.get('artifact')}` | {row.get('reason')} | "
                f"{row.get('target_period') or '—'} | {row.get('period') or '—'} |"
            )
        lines.append("")
    return lines


def _ticket_text(values: list[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def append_log(summary: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    live_gbm = summary["live_gbm_forecast"]
    main_max_hits = max(
        (row["hits"] for row in live_gbm.get("main", [])),
        default=0,
    ) if live_gbm.get("available") else None
    stage57_best_net = max((row["actual_net_rmb"] for row in summary["stage57"].get("recommendations", [])), default=0) if summary["stage57"].get("available") else None
    user_net = summary["user_purchases"].get("total_net") if summary["user_purchases"].get("available") else None
    fusion = summary.get("fusion_lines", {})
    fusion_pick5_hits = (
        {row["line"]: row["pick5_hits"] for row in fusion.get("lines", [])}
        if fusion.get("available")
        else None
    )
    artifacts = summary.get("prediction_artifacts") or {}
    best_artifact = artifacts.get("best") or {}
    line = {
        "period": summary["period"],
        "generated_at": summary["generated_at"],
        "actual_numbers": summary["actual_numbers"],
        "prediction_artifacts_best_hits": best_artifact.get("hits"),
        "prediction_artifacts_best_source": best_artifact.get("source"),
        "prediction_artifacts_best_label": best_artifact.get("label"),
        "prediction_artifacts_best_ticket": best_artifact.get("ticket"),
        "prediction_artifacts_ge4_count": artifacts.get("ge4_count"),
        "live_gbm_main_max_hits": main_max_hits,
        "stage57_best_net_rmb": stage57_best_net,
        "user_total_net_rmb": user_net,
        "fusion_lines_pick5_hits": fusion_pick5_hits,
    }
    _upsert_log_line(line)


def _upsert_log_line(line: dict[str, Any]) -> None:
    """Replace any existing log line for the same period, then append (idempotent).

    旧实现是无条件 append，同一期重跑会写多行（曾导致 136/140 各两行）。
    改为按 period upsert：重读全部行、剔除同期旧行、追加新行、整体重写。
    """
    period = str(line["period"])
    kept: list[str] = []
    if LOG_PATH.exists():
        for raw in LOG_PATH.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                if str(json.loads(raw).get("period")) == period:
                    continue
            except json.JSONDecodeError:
                kept.append(raw)  # 保留无法解析的历史行，不静默丢弃
                continue
            kept.append(raw)
    kept.append(json.dumps(line, ensure_ascii=False))
    LOG_PATH.write_text("\n".join(kept) + "\n", encoding="utf-8")


def latest_archive_period() -> str:
    candidates = sorted((p.name for p in ARCHIVE_DIR.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    if not candidates:
        raise FileNotFoundError(f"no period archives in {ARCHIVE_DIR}")
    return candidates[-1]


def settled_periods() -> set[str]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(row.get("period")) for row in rows}


def unreconciled_periods() -> list[str]:
    """已归档(有 daily 报告) + 已开奖(在 history 里) + 还没对账(无 reconciliation.json)的期。

    返回升序列表，供 --backfill 补齐断档。下一未开奖期(归档了但 history 没有)自然被排除。
    """
    settled = settled_periods()
    pending: list[str] = []
    for path in ARCHIVE_DIR.iterdir():
        if not (path.is_dir() and path.name.isdigit()):
            continue
        period = path.name
        if period not in settled:
            continue  # 未开奖,不能对账
        if not (path / "daily_prediction_report.json").exists():
            continue  # 无预测产物,无从对账
        if (path / "reconciliation.json").exists():
            continue  # 已对账
        pending.append(period)
    return sorted(pending, key=int)


def reconcile_period(period: str) -> Path:
    """对账单期: 写 reconciliation.json/.md + upsert 日志。返回 json 路径。"""
    summary = build_summary(period)
    archive_period = ARCHIVE_DIR / period
    archive_period.mkdir(parents=True, exist_ok=True)
    json_path = archive_period / "reconciliation.json"
    md_path = archive_period / "reconciliation.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, md_path)
    append_log(summary)
    print(f"[OK] reconciled {period}: {json_path}")
    return json_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile predictions with actual draw outcome")
    parser.add_argument("--period", help="period to reconcile, e.g. 2026136")
    parser.add_argument("--auto-latest", action="store_true", help="use latest archive period")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="补齐所有已归档+已开奖但未对账的期(自愈,不再依赖单次触发成功)",
    )
    args = parser.parse_args()

    if args.backfill:
        periods = unreconciled_periods()
        if not periods:
            print("[OK] no unreconciled settled periods — nothing to backfill")
            return 0
        print(f"[backfill] reconciling {len(periods)} periods: {periods}")
        for period in periods:
            reconcile_period(period)
        print(f"[OK] backfill done: {len(periods)} periods, log at {LOG_PATH}")
        return 0

    period = args.period or (latest_archive_period() if args.auto_latest else None)
    if not period:
        parser.error("must supply --period, --auto-latest, or --backfill")

    reconcile_period(period)
    print(f"[OK] appended to log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
