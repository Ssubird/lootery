"""Collect archived prediction tickets into one reconciliation table."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.artifact_generation import validate_published_generation

MIN_KENO_NUMBER = 1
MAX_KENO_NUMBER = 80
GE4_THRESHOLD = 4
FORECAST_GENERATION_FILES = ("daily_forecast.json", "live_forecast.json")
SHADOW_EVIDENCE_FILES = ("shadow_evidence_report.json", "shadow_evidence_report.md")


@dataclass(frozen=True)
class PredictionArtifactConfig:
    period: str
    archive_period: Path
    actual_numbers: frozenset[int]
    root: Path


@dataclass(frozen=True)
class ArtifactContext:
    source: str
    bucket: str
    target_period: str
    artifact: str


@dataclass(frozen=True)
class TicketBuild:
    context: ArtifactContext
    label: str
    values: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArtifactTicket:
    source: str
    bucket: str
    label: str
    target_period: str
    artifact: str
    ticket: tuple[int, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ExtractionResult:
    tickets: tuple[ArtifactTicket, ...] = ()
    skipped: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class TargetCheck:
    source: str
    artifact: str
    period: str
    target_period: str


@dataclass(frozen=True)
class RowTicketsConfig:
    source: str
    bucket: str
    rows: list[Any]
    target_period: str
    artifact: str


@dataclass(frozen=True)
class LineTicketsConfig:
    source: str
    line: dict[str, Any]
    target_period: str
    artifact: str


@dataclass(frozen=True)
class TicketBlockConfig:
    source: str
    row: dict[str, Any]
    block: Mapping[str, Any]
    target_period: str
    artifact: str


def build_prediction_artifacts(config: PredictionArtifactConfig) -> dict[str, Any]:
    extracted = _extract_all(config)
    rows = [_score_ticket(ticket, config.actual_numbers) for ticket in extracted.tickets]
    rows.sort(key=_row_sort_key)
    return {
        "available": bool(rows),
        "period": config.period,
        "row_count": len(rows),
        "source_count": len({row["source"] for row in rows}),
        "ge4_count": sum(1 for row in rows if int(row["hits"]) >= GE4_THRESHOLD),
        "best": rows[0] if rows else None,
        "rows": rows,
        "skipped": list(extracted.skipped),
    }


def _extract_all(config: PredictionArtifactConfig) -> ExtractionResult:
    tickets: list[ArtifactTicket] = []
    skipped: list[dict[str, Any]] = []
    for path, extractor in _archive_sources(config.archive_period):
        if path.exists():
            result = extractor(path, config.period, _artifact_label(path, config.root))
            tickets.extend(result.tickets)
            skipped.extend(result.skipped)
    for path, extractor, archive_name in _global_sources(config.root):
        if _has_archived_equivalent(config.archive_period, archive_name):
            continue
        if path.exists():
            result = extractor(path, config.period, _artifact_label(path, config.root))
            tickets.extend(result.tickets)
            skipped.extend(result.skipped)
    return ExtractionResult(tuple(tickets), tuple(skipped))


def _has_archived_equivalent(archive_period: Path, archive_name: str) -> bool:
    if (archive_period / archive_name).exists():
        return True
    return bool(
        archive_name == "shadow_evidence/shadow_evidence_report.json"
        and (archive_period / "stage193_anchor_deep_compressor.json").exists()
    )


def _archive_sources(archive_period: Path) -> tuple[tuple[Path, Any], ...]:
    current_forecast = _has_current_forecast_generation(archive_period)
    legacy_forecasts = () if current_forecast else (
        (archive_period / "stage40_daily_decision.json", _extract_legacy_stage40),
        (archive_period / "stage52_decision.json", _extract_legacy_stage52),
    )
    return (
        *legacy_forecasts,
        (archive_period / "live_forecast.json", _extract_live_forecast_artifact),
        (archive_period / "heuristic_live_forecast.json", _extract_heuristic_live_forecast),
        (archive_period / "daily_prediction_report.json", _extract_daily_report),
        (archive_period / "residual_attention_model.json", _extract_residual),
        (archive_period / "stage140_forward_rule_pipeline.json", _extract_stage140),
        (archive_period / "stage166_neighbor_offset_sixcode_sweep.json", _extract_stage166),
        (
            archive_period / "shadow_evidence" / "shadow_evidence_report.json",
            _extract_published_shadow_evidence,
        ),
        (archive_period / "stage193_anchor_deep_compressor.json", _extract_legacy_stage193),
    )


def _global_sources(root: Path) -> tuple[tuple[Path, Any, str], ...]:
    return (
        (
            root / "experiments" / "stage140_forward_rule_pipeline" / "forward_rule_pipeline.json",
            _extract_stage140,
            "stage140_forward_rule_pipeline.json",
        ),
        (
            root
            / "experiments"
            / "stage166_neighbor_offset_sixcode_sweep"
            / "neighbor_offset_sixcode_sweep.json",
            _extract_stage166,
            "stage166_neighbor_offset_sixcode_sweep.json",
        ),
        (
            root / "reports" / "shadow_evidence" / "shadow_evidence_report.json",
            _extract_published_shadow_evidence,
            "shadow_evidence/shadow_evidence_report.json",
        ),
        (
            root / "reports" / "stage193_anchor_deep_compressor" / "stage193_anchor_deep_compressor.json",
            _extract_legacy_stage193,
            "stage193_anchor_deep_compressor.json",
        ),
    )


def _has_current_forecast_generation(archive_period: Path) -> bool:
    if (archive_period / "generation.json").exists() or (archive_period / "daily_forecast.json").exists():
        return True
    path = archive_period / "live_forecast.json"
    if not path.exists():
        return False
    data = _read_json(path)
    return bool(data.get("target_period") or data.get("portfolio"))


def _extract_legacy_stage40(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    target = str(data.get("period") or data.get("target_period") or "")
    source = "legacy_stage40"
    skip = _target_skip(TargetCheck(source, artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    tickets = []
    if data.get("main"):
        context = ArtifactContext(source, "main", target, artifact)
        tickets.append(_ticket(TicketBuild(context, "main", data["main"].get("ticket"), _row_meta(data["main"]))))
    tickets.extend(_row_tickets(RowTicketsConfig(source, "exploration", data.get("exploration") or [], target, artifact)))
    return ExtractionResult(tuple(tickets))


def _extract_legacy_stage52(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    return _extract_live_gbm_payload(data, period, artifact, source="legacy_stage52")


def _extract_live_forecast_artifact(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    if data.get("target_period") or data.get("portfolio"):
        validate_published_generation(path.parent, FORECAST_GENERATION_FILES)
        return _extract_live_gbm_payload(data, period, artifact, source="live_gbm_forecast")
    return _extract_heuristic_payload(data, period, artifact)


def _extract_live_gbm_payload(
    data: dict[str, Any],
    period: str,
    artifact: str,
    *,
    source: str,
) -> ExtractionResult:
    target = str(data.get("target_period") or "")
    skip = _target_skip(TargetCheck(source, artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    portfolio = data.get("portfolio") or {}
    tickets = []
    tickets.extend(_row_tickets(RowTicketsConfig(source, "portfolio.main", portfolio.get("main") or [], target, artifact)))
    tickets.extend(
        _row_tickets(RowTicketsConfig(source, "portfolio.exploration", portfolio.get("exploration") or [], target, artifact))
    )
    tickets.extend(_row_tickets(RowTicketsConfig(source, "top_k", data.get("top_k") or [], target, artifact)))
    return ExtractionResult(tuple(tickets))


def _extract_heuristic_live_forecast(path: Path, period: str, artifact: str) -> ExtractionResult:
    return _extract_heuristic_payload(_read_json(path), period, artifact)


def _extract_heuristic_payload(
    data: dict[str, Any],
    period: str,
    artifact: str,
) -> ExtractionResult:
    source = "heuristic_live_forecast"
    target = str(data.get("period") or "")
    skip = _target_skip(TargetCheck(source, artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    tickets = []
    main = data.get("main") or []
    main_rows = main if isinstance(main, list) else [main]
    tickets.extend(_row_tickets(RowTicketsConfig(source, "main", main_rows, target, artifact)))
    tickets.extend(_row_tickets(RowTicketsConfig(source, "exploration", data.get("exploration") or [], target, artifact)))
    tickets.extend(_row_tickets(RowTicketsConfig(source, "top_k", data.get("top_k") or [], target, artifact)))
    return ExtractionResult(tuple(tickets))


def _extract_daily_report(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    target = str((data.get("target") or {}).get("period") or "")
    skip = _target_skip(TargetCheck("daily_three_lines", artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    tickets = []
    for line in data.get("three_lines") or []:
        tickets.extend(_line_tickets(LineTicketsConfig("daily_three_lines", line, target, artifact)))
    for line in data.get("experiment_lines") or []:
        ticket = line.get("ticket") or {}
        tickets.extend(_ticket_block(TicketBlockConfig("daily_experiment_lines", line, ticket, target, artifact)))
    return ExtractionResult(tuple(tickets))


def _extract_residual(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    current = data.get("current") or {}
    target = str(current.get("target_period") or "")
    skip = _target_skip(TargetCheck("residual_attention", artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    return ExtractionResult(tuple(_ticket_block(TicketBlockConfig("residual_attention", data, current, target, artifact))))


def _extract_stage140(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    target = str((data.get("target") or {}).get("period") or "")
    skip = _target_skip(TargetCheck("stage140", artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    tickets = []
    for row in data.get("outputs") or []:
        label = str(row.get("name") or "output")
        context = ArtifactContext("stage140", "outputs", target, artifact)
        tickets.append(_ticket(TicketBuild(context, label, row.get("numbers"), _row_meta(row))))
    return ExtractionResult(tuple(tickets))


def _extract_stage166(path: Path, period: str, artifact: str) -> ExtractionResult:
    data = _read_json(path)
    target = str(data.get("future_period") or "")
    skip = _target_skip(TargetCheck("stage166", artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    tickets = _row_tickets(RowTicketsConfig("stage166", "next_predictions", data.get("next_predictions") or [], target, artifact))
    return ExtractionResult(tuple(tickets))


def _extract_published_shadow_evidence(path: Path, period: str, artifact: str) -> ExtractionResult:
    validate_published_generation(path.parent, SHADOW_EVIDENCE_FILES)
    return _extract_shadow_evidence_payload(
        _read_json(path),
        period,
        artifact,
        source="shadow_evidence",
    )


def _extract_legacy_stage193(path: Path, period: str, artifact: str) -> ExtractionResult:
    return _extract_shadow_evidence_payload(
        _read_json(path),
        period,
        artifact,
        source="legacy_stage193",
    )


def _extract_shadow_evidence_payload(
    data: dict[str, Any],
    period: str,
    artifact: str,
    *,
    source: str,
) -> ExtractionResult:
    current = data.get("current") or {}
    target = str(current.get("period") or "")
    skip = _target_skip(TargetCheck(source, artifact, period, target))
    if skip:
        return ExtractionResult(skipped=(skip,))
    context = ArtifactContext(source, "current", target, artifact)
    strategy = (data.get("architecture") or {}).get("strategy") or source
    metadata = {
        "name": strategy,
        "source_name": "focused anchor seed6 + neighbor transform + kill-ring supplement",
    }
    user_flow = current.get("user_flow") or {}
    if user_flow.get("seed_ticket") and user_flow.get("transformed_ticket"):
        return ExtractionResult(
            (
                _ticket(TicketBuild(context, "user_flow_seed6", user_flow["seed_ticket"], metadata)),
                _ticket(
                    TicketBuild(
                        context,
                        "user_flow_retain_anchor_shift4_kill_ring6",
                        user_flow["transformed_ticket"],
                        metadata,
                    )
                ),
            )
        )
    if current.get("primary_ticket") and current.get("hedge_ticket"):
        return ExtractionResult(
            (
                _ticket(TicketBuild(context, "region_gate_primary", current["primary_ticket"], metadata)),
                _ticket(TicketBuild(context, "anchor_neighbor_hedge", current["hedge_ticket"], metadata)),
            )
        )
    if current.get("ticket"):
        legacy_meta = {**metadata, "name": "anchor_lock_fusion_deep_no_neighbor"}
        return ExtractionResult(
            (_ticket(TicketBuild(context, "anchor_deep_no_neighbor", current["ticket"], legacy_meta)),)
        )
    raise ValueError(f"{artifact}:stage193 current has no recognized ticket schema")


def _row_tickets(config: RowTicketsConfig) -> list[ArtifactTicket]:
    context = ArtifactContext(config.source, config.bucket, config.target_period, config.artifact)
    tickets: list[ArtifactTicket] = []
    for index, row in enumerate(config.rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{config.artifact}:{config.source}.{config.bucket} row {index} is not an object")
        label = f"{config.bucket}#{index}"
        if row.get("source_layer"):
            label = f"{label} {row['source_layer']}"
        if row.get("name"):
            label = f"{label} {row['name']}"
        tickets.append(_ticket(TicketBuild(context, label, row.get("ticket"), _row_meta(row))))
    return tickets


def _line_tickets(config: LineTicketsConfig) -> list[ArtifactTicket]:
    key = str(config.line.get("key") or config.line.get("source") or "line")
    metadata = _row_meta(config.line)
    return [
        _ticket(
            TicketBuild(
                ArtifactContext(config.source, "pick5", config.target_period, config.artifact),
                f"{key} pick5",
                config.line.get("pick5"),
                metadata,
            )
        ),
        _ticket(
            TicketBuild(
                ArtifactContext(config.source, "pool12", config.target_period, config.artifact),
                f"{key} pool12",
                config.line.get("pool12"),
                metadata,
            )
        ),
    ]


def _ticket_block(config: TicketBlockConfig) -> list[ArtifactTicket]:
    key = str(config.row.get("source") or config.row.get("line") or "block")
    tickets: list[ArtifactTicket] = []
    for name in ("pick5", "pool10", "pool12"):
        if config.block.get(name):
            context = ArtifactContext(config.source, name, config.target_period, config.artifact)
            tickets.append(_ticket(TicketBuild(context, f"{key} {name}", config.block.get(name), _row_meta(config.row))))
    return tickets


def _ticket(build: TicketBuild) -> ArtifactTicket:
    values = _numbers(build.values, f"{build.context.artifact}:{build.context.source}.{build.label}")
    return ArtifactTicket(
        source=build.context.source,
        bucket=build.context.bucket,
        label=build.label,
        target_period=build.context.target_period,
        artifact=build.context.artifact,
        ticket=tuple(values),
        metadata=dict(build.metadata),
    )


def _score_ticket(ticket: ArtifactTicket, actual: frozenset[int]) -> dict[str, Any]:
    hits = tuple(number for number in ticket.ticket if number in actual)
    row = {
        "source": ticket.source,
        "bucket": ticket.bucket,
        "label": ticket.label,
        "target_period": ticket.target_period,
        "artifact": ticket.artifact,
        "ticket": list(ticket.ticket),
        "size": len(ticket.ticket),
        "hits": len(hits),
        "hit_numbers": list(hits),
    }
    row.update(ticket.metadata)
    return row


def _numbers(values: Any, context: str) -> list[int]:
    if not isinstance(values, list):
        raise ValueError(f"{context} ticket must be a list")
    numbers = [int(value) for value in values]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{context} ticket has duplicate numbers: {numbers}")
    invalid = [number for number in numbers if number < MIN_KENO_NUMBER or number > MAX_KENO_NUMBER]
    if invalid:
        raise ValueError(f"{context} ticket has out-of-range numbers: {invalid}")
    return numbers


def _target_skip(check: TargetCheck) -> dict[str, Any] | None:
    if not check.target_period:
        return {"source": check.source, "artifact": check.artifact, "reason": "missing_target_period"}
    if str(check.target_period) != str(check.period):
        return {
            "source": check.source,
            "artifact": check.artifact,
            "reason": "target_period_mismatch",
            "target_period": check.target_period,
            "period": check.period,
        }
    return None


def _row_meta(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "score",
        "verifier_score",
        "source_layer",
        "rationale",
        "name",
        "type",
        "method",
        "variant",
        "consensus_3plus_count",
        "cross_line_avg",
    )
    metadata = {key: row[key] for key in keys if key in row and row[key] is not None}
    if row.get("source") is not None:
        metadata["source_name"] = row["source"]
    return metadata


def _row_sort_key(row: dict[str, Any]) -> tuple[int, int, str, str, str]:
    return (-int(row["hits"]), int(row["size"]), str(row["source"]), str(row["bucket"]), str(row["label"]))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_label(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
