from pathlib import Path

from co_data_mingpan.config import load_config
from co_data_mingpan.fusion.metrics import hit_count, hit_metric, random_adjustment
from co_data_mingpan.sources.codex_stage2 import CodexStage2Reports
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native import build_native_sources


def test_number_source_deduplicates() -> None:
    source = NumberSource.create(name="x", family="test", period="1", ranked_numbers=[1, 1, 2, 3])
    assert source.ranked_numbers == (1, 2, 3)


def test_metrics() -> None:
    assert hit_count([1, 2, 3], frozenset([2, 4])) == 1
    assert hit_metric([0, 3, 5])["ge3"] == 2


def test_random_adjustment_uses_ticket_size_specific_null() -> None:
    metric = random_adjustment((3, 3), (12, 12))
    assert metric["random_expected"] == 3.0
    assert metric["lift_vs_random"] == 0.0
    assert metric["p_one_sided"] == 0.5


def test_codex_stage2_adapter_current() -> None:
    config = load_config(Path("config") / "keno8.sample.yaml")
    reports = CodexStage2Reports(config.paths.codex_stage2_reports_dir)
    # fixture 报告的 target_period=2026122: 只有请求期与之一致才返回来源
    sources = reports.current_sources("2026122")
    assert any(source.name == "codex_target20" for source in sources)


def test_codex_stage2_adapter_refuses_stale_target() -> None:
    """陈旧报告禁止冒充当期 (曾致 data_line 16+ 期冻结同一池)。"""
    config = load_config(Path("config") / "keno8.sample.yaml")
    reports = CodexStage2Reports(config.paths.codex_stage2_reports_dir)
    assert reports.current_sources("2026153") == []


def test_codex_stage2_adapter_returns_empty_when_missing(tmp_path: Path) -> None:
    reports = CodexStage2Reports(tmp_path / "does_not_exist")
    assert reports.available() is False
    assert reports.current_sources("2026001") == []
    assert reports.historical_sources() == []


def test_build_native_sources_without_codex_produces_data_line() -> None:
    import pytest

    config = load_config(Path("config") / "keno8.sample.yaml")
    if not config.paths.predict_data.exists():
        pytest.skip(f"sample generated predict data not materialized: {config.paths.predict_data}")
    bundle = build_native_sources(config, current_codex=[], historical_codex=[])
    current_names = {source.name for source in bundle.current}
    assert {"mingpan_line", "data_line", "fusion_line", "residual_attention_reference"} <= current_names
    data_line = next(source for source in bundle.current if source.name == "data_line")
    mingpan_line = next(source for source in bundle.current if source.name == "mingpan_line")
    assert data_line.ranked_numbers != mingpan_line.ranked_numbers


def test_combine_scores_normalizes_scales() -> None:
    """尺度悬殊 (~30x) 的两个 score 面, 融合后不得被任何单边压倒。"""
    from co_data_mingpan.sources.native import combine_scores, ranked_numbers

    big = {n: 0.0 for n in range(1, 81)}
    small = {n: 0.0 for n in range(1, 81)}
    for n in range(1, 13):
        big[n] = 3000.0  # 命盘尺度
    for n in range(41, 53):
        small[n] = 95.0  # 数据线尺度
    big[60] = 3000.0
    small[60] = 95.0  # 两边共同认可的号
    fused = combine_scores(big, small, 0.45, 0.55)
    order = ranked_numbers(fused)
    assert order[0] == 60  # 双边共识号必须排第一
    top13 = set(order[:13])
    # 名次分尺度下 0.55 权重一侧整组进入前列, 0.45 一侧紧随其后, 不再单边垄断
    assert set(range(41, 53)) < top13 and 60 in top13
