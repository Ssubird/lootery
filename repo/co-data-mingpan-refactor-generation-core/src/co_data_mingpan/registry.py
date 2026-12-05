"""Artifact registry for experiment outputs (claude_方案 v7 §2, pro §1).

Single source of truth for "which artifact is currently promoted to a channel".
Replaces hard-coded vXX paths in webapp / scripts.

Schema lives at: reports/experiments/registry.json

The registry also tracks **shadow candidates** (claude_方案 v7 §10, pro §9): any
new model first lands as ``promotion_status="shadow"`` and accumulates
``shadow_period_count`` over successive draws. Promotion is **manual** — the
registry only exposes the gate state.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "reports" / "experiments" / "registry.json"
SCHEMA_VERSION = "1.0"
PROMOTION_STATUSES = ("research", "shadow", "promoted", "rejected")

DEFAULT_PROMOTION_CRITERIA: dict[str, float | int] = {
    "min_shadow_periods": 20,
    "block5_wilson_lb_min": 0.18,
    "no_hit5_roi_min": -0.10,
    "drawdown_roi_max": 0.35,
    "stage26_adj_p_min": 0.10,
}


@dataclass(frozen=True)
class Artifact:
    """One registered experiment artifact."""

    artifact_id: str
    stage: str
    channel: str
    promotion_status: str = "research"
    paths: Mapping[str, str] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    target_period: str | None = None
    commit_sha: str | None = None
    created_at: str | None = None
    input_artifacts: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.promotion_status not in PROMOTION_STATUSES:
            raise ValueError(
                f"promotion_status must be one of {PROMOTION_STATUSES}, got {self.promotion_status!r}"
            )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path: Path | None = None) -> dict[str, Any]:
    """Read registry from disk; create empty skeleton if missing."""
    path = path or REGISTRY_PATH
    if not path.exists():
        return {
            "schema_version": SCHEMA_VERSION,
            "artifacts": [],
            "promoted_by_channel": {},
            "shadow_candidates": [],
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("shadow_candidates", [])
    return data


def save(registry: Mapping[str, Any], path: Path | None = None) -> None:
    path = path or REGISTRY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": str(registry.get("schema_version", SCHEMA_VERSION)),
        "artifacts": list(registry.get("artifacts", [])),
        "promoted_by_channel": dict(registry.get("promoted_by_channel", {})),
        "shadow_candidates": list(registry.get("shadow_candidates", [])),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def get_promoted(channel: str, path: Path | None = None) -> Artifact | None:
    """Return the currently promoted artifact for a channel, or None."""
    reg = load(path)
    promoted_id = reg.get("promoted_by_channel", {}).get(channel)
    if not promoted_id:
        return None
    for entry in reg["artifacts"]:
        if entry.get("artifact_id") == promoted_id:
            return _to_artifact(entry)
    return None


def get_by_id(artifact_id: str, path: Path | None = None) -> Artifact | None:
    reg = load(path)
    for entry in reg["artifacts"]:
        if entry.get("artifact_id") == artifact_id:
            return _to_artifact(entry)
    return None


def list_by_channel(channel: str, path: Path | None = None) -> list[Artifact]:
    reg = load(path)
    return [_to_artifact(a) for a in reg["artifacts"] if a.get("channel") == channel]


def list_all(path: Path | None = None) -> list[Artifact]:
    reg = load(path)
    return [_to_artifact(a) for a in reg["artifacts"]]


def register(
    artifact: Artifact, *, promote: bool = False, path: Path | None = None
) -> Artifact:
    """Add or replace an artifact; optionally promote it on its channel.

    Returns the registered artifact (with created_at filled in if absent).
    """
    reg = load(path)
    existing = [a for a in reg["artifacts"] if a.get("artifact_id") != artifact.artifact_id]
    final = artifact if artifact.created_at else _replace(artifact, created_at=_utc_now_iso())
    if promote:
        final = _replace(final, promotion_status="promoted")
    existing.append(_to_dict(final))
    reg["artifacts"] = existing
    if promote:
        reg.setdefault("promoted_by_channel", {})[final.channel] = final.artifact_id
    save(reg, path)
    return final


def promote(artifact_id: str, channel: str, path: Path | None = None) -> Artifact:
    """Move an existing artifact to promoted status on the given channel."""
    reg = load(path)
    found = None
    for entry in reg["artifacts"]:
        if entry.get("artifact_id") == artifact_id:
            entry["promotion_status"] = "promoted"
            entry["channel"] = channel
            found = entry
            break
    if found is None:
        raise KeyError(f"artifact {artifact_id!r} not found in registry")
    reg.setdefault("promoted_by_channel", {})[channel] = artifact_id
    save(reg, path)
    return _to_artifact(found)


def reject(artifact_id: str, *, reason: str = "", path: Path | None = None) -> Artifact:
    """Mark an artifact rejected. Will clear any promotion on its channel."""
    reg = load(path)
    found = None
    for entry in reg["artifacts"]:
        if entry.get("artifact_id") == artifact_id:
            entry["promotion_status"] = "rejected"
            if reason:
                entry["note"] = (entry.get("note") or "") + f" rejected: {reason}"
            found = entry
            break
    if found is None:
        raise KeyError(f"artifact {artifact_id!r} not found")
    channel = found.get("channel")
    if channel and reg.get("promoted_by_channel", {}).get(channel) == artifact_id:
        del reg["promoted_by_channel"][channel]
    save(reg, path)
    return _to_artifact(found)


def _to_artifact(d: Mapping[str, Any]) -> Artifact:
    return Artifact(
        artifact_id=str(d["artifact_id"]),
        stage=str(d.get("stage", "")),
        channel=str(d.get("channel", "")),
        promotion_status=str(d.get("promotion_status", "research")),
        paths=dict(d.get("paths", {})),
        metrics=dict(d.get("metrics", {})),
        target_period=d.get("target_period"),
        commit_sha=d.get("commit_sha"),
        created_at=d.get("created_at"),
        input_artifacts=tuple(d.get("input_artifacts", ())),
        note=str(d.get("note", "")),
    )


def _to_dict(a: Artifact) -> dict[str, Any]:
    return {
        "artifact_id": a.artifact_id,
        "stage": a.stage,
        "channel": a.channel,
        "promotion_status": a.promotion_status,
        "paths": dict(a.paths),
        "metrics": dict(a.metrics),
        "target_period": a.target_period,
        "commit_sha": a.commit_sha,
        "created_at": a.created_at,
        "input_artifacts": list(a.input_artifacts),
        "note": a.note,
    }


def _replace(a: Artifact, **changes: Any) -> Artifact:
    """Drop-in replacement for dataclasses.replace that preserves type."""
    from dataclasses import replace as _dc_replace

    return _dc_replace(a, **changes)


# -- Shadow candidate protocol (claude_方案 v7 §10, pro §9) -----------------


def add_shadow_candidate(
    candidate_id: str,
    stage: str,
    *,
    first_shadow_period: str,
    promotion_criteria: Mapping[str, float | int] | None = None,
    note: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Register a new shadow candidate. Does NOT promote.

    Shadow candidates accumulate ``shadow_period_count`` via
    ``increment_shadow_period`` until the manual promotion gate is opened.
    """
    reg = load(path)
    candidates = list(reg.get("shadow_candidates", []))
    # Replace any existing candidate with same id
    candidates = [c for c in candidates if c.get("candidate_id") != candidate_id]
    candidate = {
        "candidate_id": candidate_id,
        "stage": stage,
        "status": "shadow",
        "first_shadow_period": str(first_shadow_period),
        "shadow_period_count": 0,
        "promotion_criteria": dict(promotion_criteria or DEFAULT_PROMOTION_CRITERIA),
        "metrics_observed": {},
        "note": note,
        "created_at": _utc_now_iso(),
    }
    candidates.append(candidate)
    reg["shadow_candidates"] = candidates
    save(reg, path)
    return candidate


def increment_shadow_period(
    candidate_id: str,
    observed_period: str,
    *,
    metrics: Mapping[str, float] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Bump shadow_period_count and merge observed metrics."""
    reg = load(path)
    found = None
    for c in reg.get("shadow_candidates", []):
        if c.get("candidate_id") == candidate_id:
            c["shadow_period_count"] = int(c.get("shadow_period_count", 0)) + 1
            c["last_observed_period"] = str(observed_period)
            if metrics:
                merged = dict(c.get("metrics_observed", {}))
                merged.update({k: float(v) for k, v in metrics.items()})
                c["metrics_observed"] = merged
            found = c
            break
    if found is None:
        raise KeyError(f"shadow candidate {candidate_id!r} not found")
    save(reg, path)
    return found


def check_promotion_gate(
    candidate_id: str, path: Path | None = None
) -> dict[str, Any]:
    """Evaluate which criteria are met for the manual promotion gate."""
    reg = load(path)
    candidate = None
    for c in reg.get("shadow_candidates", []):
        if c.get("candidate_id") == candidate_id:
            candidate = c
            break
    if candidate is None:
        raise KeyError(f"shadow candidate {candidate_id!r} not found")
    criteria = candidate.get("promotion_criteria", {})
    metrics = candidate.get("metrics_observed", {})
    period_count = int(candidate.get("shadow_period_count", 0))
    checks: list[dict[str, Any]] = []
    all_passed = True

    min_periods = int(criteria.get("min_shadow_periods", 20))
    passed = period_count >= min_periods
    all_passed &= passed
    checks.append({"criterion": "min_shadow_periods", "passed": passed,
                   "observed": period_count, "required": min_periods})

    pass_min = (
        ("block5_wilson_lb_min", "block5_wilson_lb", ">="),
        ("no_hit5_roi_min", "roi_no5", ">="),
    )
    for crit_key, metric_key, op in pass_min:
        if crit_key in criteria and metric_key in metrics:
            req = float(criteria[crit_key])
            obs = float(metrics[metric_key])
            passed = obs >= req
            all_passed &= passed
            checks.append({"criterion": crit_key, "passed": passed,
                           "observed": obs, "required": req})

    pass_max = (
        ("drawdown_roi_max", "drawdown_roi"),
        ("stage26_adj_p_min", "stage26_adj_p", ">="),  # actually p ≥ threshold
    )
    if "drawdown_roi_max" in criteria and "drawdown_roi" in metrics:
        req = float(criteria["drawdown_roi_max"])
        obs = float(metrics["drawdown_roi"])
        passed = obs <= req
        all_passed &= passed
        checks.append({"criterion": "drawdown_roi_max", "passed": passed,
                       "observed": obs, "required": req})
    if "stage26_adj_p_min" in criteria and "stage26_adj_p" in metrics:
        req = float(criteria["stage26_adj_p_min"])
        obs = float(metrics["stage26_adj_p"])
        passed = obs >= req
        all_passed &= passed
        checks.append({"criterion": "stage26_adj_p_min", "passed": passed,
                       "observed": obs, "required": req})

    return {
        "candidate_id": candidate_id,
        "ready_for_promotion": all_passed,
        "shadow_period_count": period_count,
        "checks": checks,
    }


def list_shadow_candidates(path: Path | None = None) -> list[dict[str, Any]]:
    return list(load(path).get("shadow_candidates", []))
