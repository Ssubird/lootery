"""Fingerprint contract for reusable source-anchor rows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline import base_model_versions as base_versions

CACHE_SCHEMA = "source-anchor-cache-v4"
HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ReuseOptions:
    report_basename: str
    variants: tuple[str, ...]
    pipeline_fingerprint: str


@dataclass(frozen=True)
class ReuseState:
    mode: str
    target_set: set[str]
    stored_fingerprints: Mapping[str, str]
    current_fingerprints: Mapping[str, str]
    stored_history_fingerprints: Mapping[str, str]
    current_history_fingerprints: Mapping[str, str]
    variants: tuple[str, ...]


def reusable_row_index(
    config: Any,
    context: Any,
    targets: Sequence[str],
    *,
    options: ReuseOptions,
) -> dict[tuple[str, int, str, str], Mapping[str, Any]]:
    if not config.reuse_published:
        return {}
    if not config.reuse_report.exists():
        print(f"[source-anchor] reuse report missing: {config.reuse_report}; running required rows", flush=True)
        return {}
    payload = json.loads(config.reuse_report.read_text(encoding="utf-8"))
    mode = reusable_payload_mode(config, context, payload, options=options)
    if mode is None:
        print(f"[source-anchor] reuse report incompatible: {config.reuse_report}; running required rows", flush=True)
        return {}
    state = build_reuse_state(config, context, targets, payload, mode=mode, options=options)
    rows = payload.get("rows") or []
    if not isinstance(rows, list):
        raise TypeError(f"reuse report rows must be a list: {config.reuse_report}")
    output = {}
    for row in rows:
        item = reusable_row(row, config=config, context=context, state=state)
        if item is not None:
            key, value = item
            output[key] = value
    print(f"[source-anchor] reusable rows loaded: {len(output)} from {config.reuse_report}", flush=True)
    return output


def reusable_payload_mode(
    config: Any,
    context: Any,
    payload: Mapping[str, Any],
    *,
    options: ReuseOptions,
) -> str | None:
    if payload.get("component") != options.report_basename:
        return None
    scope = payload.get("data_scope") or {}
    architecture = payload.get("architecture") or {}
    structural_match = (
        tuple(int(value) for value in scope.get("lag_periods") or []) == config.lag_periods
        and int(scope.get("max_pairs_per_period") or -1) == config.max_pairs_per_period
        and tuple(str(value) for value in architecture.get("variants") or []) == options.variants
    )
    if not structural_match:
        return None
    stored_pipeline = str(scope.get("pipeline_fingerprint") or "")
    return CACHE_SCHEMA if scope.get("cache_schema") == CACHE_SCHEMA and stored_pipeline == options.pipeline_fingerprint else None


def build_reuse_state(
    config: Any,
    context: Any,
    targets: Sequence[str],
    payload: Mapping[str, Any],
    *,
    mode: str,
    options: ReuseOptions,
) -> ReuseState:
    selected_stamps = selected_version_stamps(config, context, targets)
    current = current_version_fingerprints(context.versions, selected_stamps)
    stored_history = payload_target_history_fingerprints(payload)
    current_history = target_history_fingerprints(context.history, targets)
    return ReuseState(
        mode,
        {str(target) for target in targets},
        payload_version_fingerprints(payload),
        current,
        stored_history,
        current_history,
        options.variants,
    )


def selected_version_stamps(config: Any, context: Any, targets: Sequence[str]) -> set[str]:
    stamps = set()
    for target in targets:
        for lag in config.lag_periods:
            version = base_versions.select_version_for_lag(target, context.versions, lag)
            if version is not None:
                stamps.add(version.stamp)
    return stamps


def reusable_row(
    row: Mapping[str, Any],
    *,
    config: Any,
    context: Any,
    state: ReuseState,
) -> tuple[tuple[str, int, str, str], Mapping[str, Any]] | None:
    target = str(row.get("target") or "")
    variant = str(row.get("variant") or "")
    lag = int(row.get("requested_lag") or 0)
    if target not in state.target_set or lag not in config.lag_periods or variant not in state.variants:
        return None
    version = base_versions.select_version_for_lag(target, context.versions, lag)
    if version is None or str(row.get("base_stamp") or "") != version.stamp:
        return None
    if str(row.get("base_cutoff") or "") != version.cutoff:
        return None
    if state.stored_fingerprints.get(version.stamp) != state.current_fingerprints.get(version.stamp):
        return None
    if state.stored_history_fingerprints.get(target) != state.current_history_fingerprints.get(target):
        return None
    return (target, lag, version.stamp, variant), dict(row)


def pipeline_fingerprint(
    config: Any,
    *,
    code_sha: str,
    variants: Sequence[str],
    profile_weights: Mapping[str, Any],
) -> str:
    payload = {
        "schema_version": CACHE_SCHEMA,
        "code_sha": code_sha,
        "config": {
            "lag_periods": list(config.lag_periods),
            "topk_size": config.topk_size,
            "max_main": config.max_main,
            "max_exploration": config.max_exploration,
            "max_shared_numbers": config.max_shared_numbers,
            "classifier_seed": config.classifier_seed,
            "max_pairs_per_period": config.max_pairs_per_period,
        },
        "profile_weights": profile_weights,
        "variants": list(variants),
    }
    return mapping_sha256(payload)


def version_fingerprint(version: Any) -> str:
    payload = {
        "stamp": version.stamp,
        "cutoff": version.cutoff,
        "first_period": version.first_period,
        "policy_rows": file_sha256(version.policy_rows_path),
        "base_events": file_sha256(version.base_events_path),
        "residual_memory": file_sha256(version.residual_memory_path),
    }
    return mapping_sha256(payload)


def current_version_fingerprints(versions: Sequence[Any], stamps: set[str]) -> dict[str, str]:
    return {version.stamp: version_fingerprint(version) for version in versions if version.stamp in stamps}


def payload_version_fingerprints(payload: Mapping[str, Any]) -> Mapping[str, str]:
    raw = (payload.get("data_scope") or {}).get("version_fingerprints") or {}
    if not isinstance(raw, Mapping):
        return {}
    return {str(stamp): str(value) for stamp, value in raw.items()}


def payload_target_history_fingerprints(payload: Mapping[str, Any]) -> Mapping[str, str]:
    raw = (payload.get("data_scope") or {}).get("target_history_fingerprints") or {}
    if not isinstance(raw, Mapping):
        return {}
    return {str(target): str(value) for target, value in raw.items()}


def target_history_fingerprints(history: Sequence[Mapping[str, Any]], targets: Sequence[str]) -> dict[str, str]:
    ordered = sorted((dict(row) for row in history), key=lambda row: int(str(row["period"])))
    return {
        str(target): mapping_sha256(
            {"history": [row for row in ordered if int(str(row["period"])) <= int(str(target))]}
        )
        for target in targets
    }


def mapping_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
