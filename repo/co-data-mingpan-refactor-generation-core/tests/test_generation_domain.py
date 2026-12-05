from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import pytest

from co_data_mingpan.artifact_generation import (
    json_generation_id,
    publish_generation,
    validate_published_generation,
)
from co_data_mingpan import artifact_generation
from co_data_mingpan.evaluation.expanded_ticket_pool import CandidateTicket
from co_data_mingpan.domain.selection import (
    DISJOINT,
    DiversityPortfolioSelector,
    PortfolioSelectionRequest,
    RankedCandidate,
    ScoredPortfolioRequest,
    build_portfolio,
)


def _scored_request(rows, *, max_shared: int, topk_size: int = 3) -> ScoredPortfolioRequest:
    return ScoredPortfolioRequest(
        scores={tuple(ticket): score for ticket, score, _ in rows},
        candidates=tuple(CandidateTicket(tuple(t), layer, 1.0) for t, _, layer in rows),
        topk_size=topk_size,
        max_main=5,
        max_exploration=2,
        max_shared_numbers=max_shared,
    )


_ROWS = [
    ([1, 2, 3, 4, 5], 1.0, "baseline"),
    ([1, 2, 3, 6, 7], 0.9, "top_prob"),
    ([8, 9, 10, 11, 12], 0.8, "residual_aug"),
]


def test_overlap_gate_drops_tickets_sharing_too_many_numbers() -> None:
    payload = build_portfolio(_scored_request(_ROWS, max_shared=1), DiversityPortfolioSelector())

    # [1,2,3,6,7] 与已选的 [1,2,3,4,5] 共 3 个号，超过上限 1，被剔除
    assert [row["ticket"] for row in payload["main"]] == [[1, 2, 3, 4, 5], [8, 9, 10, 11, 12]]
    assert payload["distinct_numbers"] == 10
    assert payload["main_shortfall"] == 3
    assert payload["abstain"] is False


def test_gate_ceiling_keeps_every_candidate() -> None:
    payload = build_portfolio(_scored_request(_ROWS, max_shared=5), DiversityPortfolioSelector())

    assert len(payload["main"]) == 3
    assert payload["max_shared_numbers"] == 5


def test_selection_searches_beyond_topk_size() -> None:
    """``topk_size`` 只截断展示用的列表，不能限制去重号门控的搜索范围。"""
    payload = build_portfolio(
        _scored_request(_ROWS, max_shared=DISJOINT, topk_size=1),
        DiversityPortfolioSelector(),
    )

    assert [row["ticket"] for row in payload["main"]] == [[1, 2, 3, 4, 5], [8, 9, 10, 11, 12]]


def test_portfolio_request_is_frozen() -> None:
    request = PortfolioSelectionRequest(
        ranked_candidates=(RankedCandidate((1, 2, 3, 4, 5), 1.0, "baseline"),),
        max_main=5,
        max_exploration=2,
        max_shared_numbers=DISJOINT,
    )

    with pytest.raises(FrozenInstanceError):
        request.max_main = 3  # type: ignore[misc]


def _write_json(path: Path, generation_id: str, value: int = 1) -> None:
    path.write_text(
        json.dumps({"generation_id": generation_id, "value": value}),
        encoding="utf-8",
    )


def test_publish_and_validate_mixed_json_markdown_generation(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    destination = tmp_path / "published"
    source_dir.mkdir()
    generation_id = "generation:2026-08-07"
    report = source_dir / "report.json"
    markdown = source_dir / "report.md"
    _write_json(report, generation_id)
    markdown.write_text("# evidence\n", encoding="utf-8")
    sources = {"report.json": report, "report.md": markdown}

    publish_generation(sources, destination, generation_id=generation_id)

    assert validate_published_generation(destination, tuple(sources)) == generation_id


def test_validate_rejects_published_hash_corruption(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    destination = tmp_path / "published"
    _write_json(source, "g1")
    publish_generation({"source.json": source}, destination, generation_id="g1")
    (destination / "source.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        validate_published_generation(destination, ("source.json",))


def test_validate_rejects_marker_file_set_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    destination = tmp_path / "published"
    _write_json(source, "g1")
    publish_generation({"source.json": source}, destination, generation_id="g1")

    with pytest.raises(ValueError, match="file set mismatch"):
        validate_published_generation(destination, ("other.json",))


def test_validate_rejects_missing_published_member(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    destination = tmp_path / "published"
    _write_json(source, "g1")
    publish_generation({"source.json": source}, destination, generation_id="g1")
    (destination / "source.json").unlink()

    with pytest.raises(FileNotFoundError, match="files missing"):
        validate_published_generation(destination, ("source.json",))


def test_json_generation_id_rejects_mixed_generation(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    _write_json(first, "g1")
    _write_json(second, "g2")

    with pytest.raises(ValueError, match="generation mismatch"):
        json_generation_id({"first.json": first, "second.json": second})


def test_generation_marker_is_the_last_publication_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_dir = tmp_path / "source"
    destination = tmp_path / "published"
    source_dir.mkdir()
    first = source_dir / "first.json"
    second = source_dir / "second.json"
    _write_json(first, "g1")
    _write_json(second, "g1")
    replaced: list[str] = []
    real_replace = artifact_generation.os.replace

    def record_replace(source: Path, target: Path) -> None:
        replaced.append(Path(target).name)
        real_replace(source, target)

    monkeypatch.setattr(artifact_generation.os, "replace", record_replace)

    publish_generation(
        {"first.json": first, "second.json": second},
        destination,
        generation_id="g1",
    )

    assert replaced == ["first.json", "second.json", "generation.json"]
