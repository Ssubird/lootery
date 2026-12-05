"""Build current and historical source sets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.repositories import LotteryHistoryRepository, PredictDataRepository
from co_data_mingpan.sources.codex_stage2 import CodexStage2Reports
from co_data_mingpan.sources.models import NumberSource, validate_actual_consistency
from co_data_mingpan.sources.native import build_native_sources


@dataclass(frozen=True)
class SourceSet:
    current: tuple[NumberSource, ...]
    historical: tuple[NumberSource, ...]

    def by_name(self) -> dict[str, NumberSource]:
        return {source.name: source for source in self.current}


class SourceProvider(Protocol):
    name: str

    def current(self, period: str) -> Sequence[NumberSource]:
        ...

    def historical(self) -> Sequence[NumberSource]:
        ...


@dataclass(frozen=True)
class CodexStage2Provider:
    config: AppConfig
    name: str = "codex_stage2"

    def current(self, period: str) -> tuple[NumberSource, ...]:
        if self.name not in self.config.features.enabled_sources:
            return ()
        reports = CodexStage2Reports(self.config.paths.codex_stage2_reports_dir)
        return tuple(reports.current_sources(period))

    def historical(self) -> tuple[NumberSource, ...]:
        if self.name not in self.config.features.enabled_sources:
            return ()
        reports = CodexStage2Reports(self.config.paths.codex_stage2_reports_dir)
        return tuple(reports.historical_sources())


@dataclass(frozen=True)
class StaticSourceProvider:
    current_sources: tuple[NumberSource, ...]
    historical_sources: tuple[NumberSource, ...]
    name: str

    def current(self, period: str) -> tuple[NumberSource, ...]:
        _ = period
        return self.current_sources

    def historical(self) -> tuple[NumberSource, ...]:
        return self.historical_sources


def build_source_set(config: AppConfig) -> SourceSet:
    actual_map = LotteryHistoryRepository(config.paths.raw_history).actual_map()
    target = PredictDataRepository(config.paths.predict_data).target_period()
    codex = CodexStage2Provider(config)
    codex_current = codex.current(target)
    codex_historical = codex.historical()
    native_bundle = build_native_sources(config, list(codex_current), list(codex_historical))
    native = StaticSourceProvider(
        current_sources=native_bundle.current,
        historical_sources=native_bundle.historical,
        name="native",
    )
    return assemble_source_set((native, codex), target, actual_map)


def assemble_source_set(
    providers: Sequence[SourceProvider],
    target_period: str,
    actual_map: dict[str, frozenset[int]],
) -> SourceSet:
    current = [source for provider in providers for source in provider.current(target_period)]
    historical_raw = [source for provider in providers for source in provider.historical()]
    historical = attach_all(historical_raw, actual_map)
    validate_actual_consistency(historical)
    return SourceSet(current=tuple(current), historical=tuple(historical))


def attach_all(sources: Sequence[NumberSource], actual_map: dict[str, frozenset[int]]) -> list[NumberSource]:
    return [attach_actual(source, actual_map) for source in sources]


def attach_actual(source: NumberSource, actual_map: dict[str, frozenset[int]]) -> NumberSource:
    """只替换开奖号, 其余字段 (含 ``surface``) 原样保留。

    这里曾经用 ``NumberSource.create`` 重建, 于是每条历史线的校准概率在回填开奖号时
    被无声丢弃 —— 与 ``sources_from_scores`` 丢分数是同一类错误, 都发生在"重建"边界。
    """
    actual = actual_map.get(source.period, source.actual_numbers)
    if actual == source.actual_numbers:
        return source
    return replace(source, actual_numbers=actual)
