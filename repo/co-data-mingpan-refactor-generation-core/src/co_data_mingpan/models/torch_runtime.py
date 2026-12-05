"""Centralised PyTorch runtime helpers shared by all LotteryGPT modules.

This module owns the optional-torch import path, the autocast / GradScaler
shims, and the checkpoint schema. Other models should import from here rather
than reimplementing the same boilerplate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

DEEP_INSTALL_HINT = "PyTorch is required. Install with: pip install -e '.[deep]'"
CHECKPOINT_SCHEMA_VERSION = 1


def require_torch():
    """Return ``(torch, nn, DataLoader, TensorDataset)`` or raise a clear error."""

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(DEEP_INSTALL_HINT) from exc
    return torch, nn, DataLoader, TensorDataset


def configure_thread_budget(max_threads: int = 4) -> None:
    """Bound the torch CPU thread count to be friendly on shared workstations.

    Failures are logged to ``stderr`` so silent fallbacks never hide a missing
    install. The caller decides whether to continue.
    """

    try:
        import torch

        torch.set_num_threads(max(1, min(int(torch.get_num_threads()), int(max_threads))))
    except Exception as exc:  # pragma: no cover - environment specific
        import sys

        print(f"[torch_runtime] thread budget skipped: {exc}", file=sys.stderr)


def autocast(torch_module, *, amp_enabled: bool):
    if hasattr(torch_module, "amp") and hasattr(torch_module.amp, "autocast"):
        return torch_module.amp.autocast("cuda", enabled=amp_enabled)
    return torch_module.cuda.amp.autocast(enabled=amp_enabled)


def grad_scaler(torch_module, *, amp_enabled: bool):
    if hasattr(torch_module, "amp") and hasattr(torch_module.amp, "GradScaler"):
        return torch_module.amp.GradScaler("cuda", enabled=amp_enabled)
    return torch_module.cuda.amp.GradScaler(enabled=amp_enabled)


def default_device() -> str:
    torch, _, _, _ = require_torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_checkpoint_payload(
    path: Path | str,
    *,
    schema_label: str,
    state_dict: Mapping[str, Any],
    config: Mapping[str, Any],
    history: Mapping[str, Any] | None = None,
    extras: Mapping[str, Any] | None = None,
) -> None:
    torch, _, _, _ = require_torch()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "schema_label": str(schema_label),
        "state_dict": dict(state_dict),
        "config": dict(config),
    }
    if history is not None:
        payload["history"] = dict(history)
    if extras is not None:
        payload["extras"] = dict(extras)
    torch.save(payload, target)


def load_checkpoint_payload(
    path: Path | str,
    *,
    map_location: str | None = None,
) -> dict[str, Any]:
    torch, _, _, _ = require_torch()
    location = map_location or default_device()
    payload = torch.load(Path(path), map_location=location)
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint at {path} must be a mapping, got {type(payload).__name__}")
    return dict(payload)
