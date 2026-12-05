"""Tests for models/torch_runtime.py."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from co_data_mingpan.models.torch_runtime import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    autocast,
    default_device,
    grad_scaler,
    load_checkpoint_payload,
    require_torch,
    save_checkpoint_payload,
)


def test_require_torch_returns_quartet() -> None:
    runtime = require_torch()
    assert len(runtime) == 4
    torch_module, nn_module, data_loader, tensor_dataset = runtime
    assert torch_module is torch
    assert nn_module.__name__.endswith("nn")
    assert data_loader.__name__ == "DataLoader"
    assert tensor_dataset.__name__ == "TensorDataset"


def test_grad_scaler_returns_scaler_instance() -> None:
    scaler = grad_scaler(torch, amp_enabled=False)
    assert hasattr(scaler, "scale")
    assert hasattr(scaler, "unscale_")


def test_autocast_returns_context_manager() -> None:
    context = autocast(torch, amp_enabled=False)
    assert hasattr(context, "__enter__")
    assert hasattr(context, "__exit__")


def test_default_device_is_cpu_or_cuda() -> None:
    device = default_device()
    assert device in {"cpu", "cuda"}


def test_save_and_load_checkpoint_payload(tmp_path) -> None:
    path = tmp_path / "ckpt.pt"
    save_checkpoint_payload(
        path,
        schema_label="TestModel-v1",
        state_dict={"linear.weight": torch.zeros(2, 3)},
        config={"d_model": 8},
        history={"train_loss": [0.5, 0.3]},
        extras={"note": "smoke"},
    )
    payload = load_checkpoint_payload(path, map_location="cpu")
    assert payload["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert payload["schema_label"] == "TestModel-v1"
    assert payload["config"] == {"d_model": 8}
    assert payload["history"]["train_loss"] == [0.5, 0.3]
    assert payload["extras"] == {"note": "smoke"}
    assert payload["state_dict"]["linear.weight"].shape == (2, 3)
