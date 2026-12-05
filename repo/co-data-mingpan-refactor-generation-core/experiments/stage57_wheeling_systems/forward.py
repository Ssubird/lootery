"""Forward 推荐：将 stage57 top configs 应用到当前未开奖期 (live forecast).

读 reports/daily_keno8/keno8_live_forecast.json 的 top_k，按 score 聚合得
verifier-weighted ranking，然后给 top-N stage57 配置生成具体票号清单。
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from co_data_mingpan.constants import BASE_STAKE  # noqa: E402
from co_data_mingpan.evaluation.roi import (  # noqa: E402
    PAYOUT_TABLES,
    PLAY_SIZE,
    expand_dantuo,
)

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from .payout_extra import XUAN9_PAYOUT, XUAN10_PAYOUT  # noqa: E402


if "xuan9" not in PAYOUT_TABLES:
    PAYOUT_TABLES["xuan9"] = XUAN9_PAYOUT
    PLAY_SIZE["xuan9"] = 9
if "xuan10" not in PAYOUT_TABLES:
    PAYOUT_TABLES["xuan10"] = XUAN10_PAYOUT
    PLAY_SIZE["xuan10"] = 10


def _load_top_configs(report_path: Path, *, top_n: int = 20) -> list[dict]:
    """读 stage57_report.json，取 top-N null-gate 通过的配置."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    configs = data.get("configs") or []
    # 排序：先 null_pass true 优先，再按 ROI
    configs_sorted = sorted(
        configs,
        key=lambda c: (
            0 if c.get("null_pass") else 1,
            -c.get("roi", -1.0),
        ),
    )
    return configs_sorted[:top_n]


def _config_to_rec(cfg: dict) -> dict:
    play = cfg["play"]
    mode = cfg["mode"]
    cmeta = cfg["config"]
    if mode == "single":
        return {"label": f"{play} single (1注)", "play": play, "mode": "single"}
    if mode == "fushi":
        return {
            "label": f"{play} 复式 pool={cmeta['pool_size']} ({cmeta['ticket_count']}注)",
            "play": play, "mode": "fushi", "pool": cmeta["pool_size"],
        }
    if mode == "wheel_cover":
        return {
            "label": f"{play} 缩水 {cmeta['wheel_label']} ({cmeta['ticket_count']}注)",
            "play": play, "mode": "wheel",
            "pool": cmeta["pool_size"], "t": cmeta["guarantee_t"],
        }
    if mode == "dantuo":
        return {
            "label": f"{play} 胆拖 dan={cmeta['dan_count']} tuo={cmeta['tuo_count']} ({cmeta['ticket_count']}注)",
            "play": play, "mode": "dantuo",
            "dan": cmeta["dan_count"], "tuo": cmeta["tuo_count"],
        }
    if mode == "dan_wheel":
        return {
            "label": f"{play} 胆拖缩水 {cmeta['wheel_label']} ({cmeta['ticket_count']}注)",
            "play": play, "mode": "dan_wheel",
            "dan": cmeta["dan_count"],
            "tuo_pool": cmeta["tuo_pool_size"],
            "tuo_t": cmeta["tuo_guarantee_t"],
        }
    raise ValueError(f"unknown mode: {mode}")


def _ranking_from_live(live: dict) -> list[int]:
    weighted: dict[int, float] = {}
    for ticket in live.get("top_k") or []:
        score = float(ticket.get("score") or 0.0)
        for num in ticket.get("ticket") or []:
            weighted[int(num)] = weighted.get(int(num), 0.0) + score
    return [num for num, _ in sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))]


def _ranking_from_stage52(decision: dict) -> list[int]:
    """与 backtest archive_rolling 模式同一 schema (stage52 top_k weighted union)."""
    weighted: dict[int, float] = {}
    for ticket in decision.get("top_k") or []:
        score = float(ticket.get("score") or 0.0)
        for num in ticket.get("ticket") or []:
            weighted[int(num)] = weighted.get(int(num), 0.0) + score
    return [num for num, _ in sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))]


def _resolve_forward_ranking(target_period: str, live: dict) -> tuple[list[int], dict]:
    """优先用 archive/<period>/stage52_decision.json (与 backtest 同一来源)，
    没有则 fallback 到 live_forecast.top_k (老路径)。

    返回 (ranking, source_info)。
    """
    archive_path = _ROOT / "reports" / "archive" / target_period / "stage52_decision.json"
    if archive_path.exists():
        decision = json.loads(archive_path.read_text(encoding="utf-8"))
        ranking = _ranking_from_stage52(decision)
        return ranking, {
            "source": "archive_stage52_decision",
            "path": str(archive_path.relative_to(_ROOT)),
            "top_k_count": len(decision.get("top_k") or []),
            "consistent_with_backtest": True,
        }
    ranking = _ranking_from_live(live)
    return ranking, {
        "source": "live_forecast_top_k",
        "path": "reports/daily_keno8/keno8_live_forecast.json",
        "top_k_count": len(live.get("top_k") or []),
        "consistent_with_backtest": False,
        "warning": (
            f"stage52 archive 当期 ({target_period}) 不存在 → fallback 到 live_forecast。"
            "ranking 宽度可能比 backtest 的 stage52 portfolio 窄，forward 结果与回测 ROI 可比性下降。"
            "运行一次 🚀 一键全更新 把当期归档后再来就能复用 backtest 同一 ranking。"
        ),
    }


def _build_tickets(rec: dict, ranking: list[int]) -> list[tuple[int, ...]] | None:
    play = rec["play"]
    k = PLAY_SIZE[play]
    mode = rec["mode"]
    if mode == "single":
        return [tuple(ranking[:k])] if len(ranking) >= k else None
    if mode == "fushi":
        pool_size = rec["pool"]
        if len(ranking) < pool_size:
            return None
        pool = ranking[:pool_size]
        return [tuple(c) for c in combinations(pool, k)]
    if mode == "wheel":
        pool_size = rec["pool"]
        if len(ranking) < pool_size:
            return None
        pool = ranking[:pool_size]
        return greedy_cover_tickets(pool, k=k, t=rec["t"])
    if mode == "dantuo":
        dan_count = rec["dan"]
        tuo_count = rec["tuo"]
        needed = dan_count + tuo_count
        if dan_count >= k or len(ranking) < needed:
            return None
        return list(expand_dantuo(tuple(ranking[:dan_count]), tuple(ranking[dan_count:needed]), play=play))
    if mode == "dan_wheel":
        dan_count = rec["dan"]
        tuo_pool_size = rec["tuo_pool"]
        guarantee_t = rec["tuo_t"]
        tuo_k = k - dan_count
        needed = dan_count + tuo_pool_size
        if dan_count >= k or len(ranking) < needed:
            return None
        dan = tuple(ranking[:dan_count])
        tuo_pool = list(ranking[dan_count:needed])
        tuo_tickets = greedy_cover_tickets(tuo_pool, k=tuo_k, t=guarantee_t)
        return [tuple(sorted(set(dan) | set(t))) for t in tuo_tickets]
    return None


def _top_prize(play: str) -> float:
    return max(PAYOUT_TABLES[play].values())


def generate_forward(top_n: int = 20) -> dict:
    live_path = _ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json"
    report_path = _ROOT / "reports" / "stage57_wheeling" / "stage57_report.json"
    live = json.loads(live_path.read_text(encoding="utf-8"))
    period = str(live.get("period"))
    ranking, ranking_source = _resolve_forward_ranking(period, live)

    top_configs = _load_top_configs(report_path, top_n=top_n)
    recommendations = [_config_to_rec(c) for c in top_configs]

    out = {
        "stage": "stage57_forward",
        "target_period": period,
        "ranking_source": ranking_source,
        "ranking_top_30": ranking[:30],
        "ranking_length": len(ranking),
        "recommendations": [],
    }
    for rec, src_cfg in zip(recommendations, top_configs):
        tickets = _build_tickets(rec, ranking)
        if not tickets:
            out["recommendations"].append({
                "label": rec["label"], "skipped": "ranking not long enough",
                "stage57_roi": src_cfg.get("roi"),
            })
            continue
        play = rec["play"]
        bet_count = len(tickets)
        stake = BASE_STAKE * bet_count
        max_top = _top_prize(play)
        max_payout = max_top * bet_count
        out["recommendations"].append({
            "label": rec["label"],
            "play": play,
            "mode": rec["mode"],
            "bet_count": bet_count,
            "stake_rmb": round(stake, 2),
            "top_prize_per_ticket": max_top,
            "tickets": [list(t) for t in tickets],
            "stage57_roi": src_cfg.get("roi"),
            "stage57_payout_periods": src_cfg.get("payout_periods"),
            "stage57_period_count": src_cfg.get("period_count"),
            "stage57_total_net": src_cfg.get("total_net"),
            "stage57_null_p": src_cfg.get("null_p_value"),
            "stage57_bootstrap_p_pos": src_cfg.get("bootstrap_p_roi_positive"),
        })
    return out


def write_forward(payload: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage57_forward.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    lines = [
        f"# Stage57 · target {payload['target_period']} forward 推荐",
        "",
        f"- ranking 长度: {payload['ranking_length']}",
        f"- ranking top-30: {payload['ranking_top_30']}",
        "",
        "## 推荐配置（来自 stage57_report，按 null-gate + ROI 排序）",
        "",
        "| # | 配置 | 票数 | 投入¥ | 单注最高奖 | 30期ROI | 中奖期 | 30期净 | null_p | boot_p_pos | 票号样例 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, rec in enumerate(payload["recommendations"], 1):
        if rec.get("skipped"):
            lines.append(f"| {i} | {rec['label']} | — | — | — | — | — | — | — | — | (skipped: {rec['skipped']}) |")
            continue
        sample_t = rec["tickets"][:2]
        sample = "; ".join("[" + ",".join(str(x) for x in t) + "]" for t in sample_t)
        if len(rec["tickets"]) > 2:
            sample += f" …(+{len(rec['tickets']) - 2})"
        roi = rec.get("stage57_roi", 0)
        np_ = rec.get("stage57_null_p")
        np_str = f"{np_:.3f}" if np_ is not None else "—"
        bp = rec.get("stage57_bootstrap_p_pos")
        bp_str = f"{bp:.2f}" if bp is not None else "—"
        pp = rec.get("stage57_payout_periods", 0)
        pc = rec.get("stage57_period_count", 30)
        net = rec.get("stage57_total_net", 0)
        lines.append(
            f"| {i} | {rec['label']} | {rec['bet_count']} | {rec['stake_rmb']:.0f} | "
            f"{rec['top_prize_per_ticket']:.0f} | {roi:+.2%} | {pp}/{pc} | {net:+.0f} | "
            f"{np_str} | {bp_str} | {sample} |"
        )
    lines.extend([
        "",
        "## 完整票号清单 (按推荐顺序)",
        "",
    ])
    for i, rec in enumerate(payload["recommendations"], 1):
        if rec.get("skipped"):
            continue
        lines.append(f"### {i}. {rec['label']}  ·  {rec['bet_count']} 注  ·  ¥{rec['stake_rmb']:.0f}")
        lines.append("")
        for t in rec["tickets"]:
            lines.append(f"- {t}")
        lines.append("")
    (output_dir / "stage57_forward.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    payload = generate_forward()
    out_dir = _ROOT / "reports" / "stage57_wheeling"
    write_forward(payload, out_dir)
    n_ok = sum(1 for r in payload["recommendations"] if not r.get("skipped"))
    print(f"[stage57_forward] period={payload['target_period']} recommendations={n_ok}/{len(payload['recommendations'])}")
    print(f"[stage57_forward] {out_dir/'stage57_forward.md'}")


if __name__ == "__main__":
    main()
