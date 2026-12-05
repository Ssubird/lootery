"""Internal adapter for legacy codex Stage2 report shapes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.number_utils import unique_numbers
from co_data_mingpan.sources.models import NumberSource

log = logging.getLogger(__name__)


class CodexStage2Reports:
    REQUIRED_FILES = (
        "report_stage2_ticket_allocator_dual_100.json",
        "report_stage2_pool15_mix_100.json",
        "prediction_report.json",
        "report_stage2_best_live.json",
        "stage2_prediction_ledger.json",
    )

    def __init__(self, report_dir: Path) -> None:
        self.report_dir = report_dir

    def available(self) -> bool:
        return all((self.report_dir / name).exists() for name in self.REQUIRED_FILES)

    def validate(self) -> None:
        missing = [name for name in self.REQUIRED_FILES if not (self.report_dir / name).exists()]
        if missing:
            raise FileNotFoundError(f"missing codex Stage2 reports: {missing}")

    def current_sources(self, period: str) -> list[NumberSource]:
        if not self.available():
            return []
        prediction = read_json(self.report_dir / "prediction_report.json")
        report_target = str(prediction.get("target_period") or "")
        if report_target != str(period):
            # 陈旧报告禁止冒充当期: 曾把 target=2026122 的旧内容贴上请求期标签,
            # 导致 data_line 连续 16+ 期冻结输出同一池。返回空让调用方走
            # native_data_scores 自给路径 (native.build_current 的既有显式分支)。
            log.warning(
                "codex_stage2 current report target=%s != requested period=%s — refusing stale sources",
                report_target or "<missing>",
                period,
            )
            return []
        live = read_json(self.report_dir / "report_stage2_best_live.json")
        rows = current_mapping(prediction, live)
        return [
            NumberSource.create(name=name, family="codex_stage2", period=period, ranked_numbers=numbers)
            for name, numbers in rows.items()
        ]

    def historical_sources(self) -> list[NumberSource]:
        if not self.available():
            return []
        alloc = rows_by_period(read_json(self.report_dir / "report_stage2_ticket_allocator_dual_100.json").get("period_rows", []))
        pool = rows_by_period(read_json(self.report_dir / "report_stage2_pool15_mix_100.json").get("period_rows", []))
        sources: list[NumberSource] = []
        for period in sorted(set(alloc) & set(pool), key=int):
            actual = frozenset(unique_numbers(alloc[period].get("actual_numbers", [])))
            for name, numbers in historical_mapping(alloc[period], pool[period]).items():
                sources.append(NumberSource.create(name=name, family="codex_stage2", period=period, ranked_numbers=numbers, actual_numbers=actual))
        return sources


def current_mapping(prediction: Mapping[str, Any], live: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    target20 = joined(live.get("recommended_target20", {}) or live.get("recommended_target20_plan", {}))
    if not target20:
        target20 = joined(prediction.get("recommended_target20", {}))
    return {
        "codex_single_cover": ticket(live.get("recommended_ticket_plan", {}).get("single_action_baseline", {})),
        "codex_single_end2end": ticket(live.get("recommended_ticket_plan", {}).get("single_model_selected", {})),
        "codex_target20": target20,
        "codex_pool_quant": numbers_from(live.get("pool15_quant_mix", [])),
        "codex_pool_super": numbers_from(live.get("pool15_quant_plus_mix", [])),
        "codex_pool_cold": numbers_from(prediction.get("supplemental_single", [])) + target20,
    }


def historical_mapping(alloc: Mapping[str, Any], pool: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    return {
        "codex_single_cover": ticket(alloc.get("single_cover_cut", {})),
        "codex_single_end2end": ticket(alloc.get("single_end2end", {})),
        "codex_target20": joined(alloc.get("recommended_target20", {})),
        "codex_cover2x10": joined(alloc.get("pool_cover_2x10", {})),
        "codex_cover3x9": joined(alloc.get("pool_cover_3x9", {})),
        "codex_pool_quant": pool_numbers(pool.get("pool15_quant_mix", {})),
        "codex_pool_super": pool_numbers(pool.get("pool15_super_mix", {})),
        "codex_pool_cold": pool_numbers(pool.get("cold_skip_pool15", {})),
    }


def rows_by_period(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(row["period"]): row for row in rows}


def ticket(row: Mapping[str, Any]) -> tuple[int, ...]:
    if not row:
        return ()
    if "tickets" in row:
        return numbers_from(row.get("tickets", {}).get("main", []))
    return numbers_from(row.get("numbers") or row.get("main") or row.get("ticket") or [])


def joined(row: Mapping[str, Any]) -> tuple[int, ...]:
    if not row:
        return ()
    return numbers_from(list(row.get("dan", [])) + list(row.get("tuo", [])) + list(row.get("numbers", [])))


def pool_numbers(row: Mapping[str, Any]) -> tuple[int, ...]:
    if not row:
        return ()
    return numbers_from(row.get("numbers", []))


def numbers_from(values: Any) -> tuple[int, ...]:
    if isinstance(values, Mapping):
        values = values.get("numbers") or values.get("main") or []
    return unique_numbers(tuple(values or ()))
