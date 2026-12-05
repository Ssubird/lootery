"""Report whether the current Python environment can train with CUDA."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
import shutil
import subprocess
from typing import Any


def torch_report() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"torch_import_ok": False, "error": repr(exc)}
    report: dict[str, Any] = {
        "torch_import_ok": True,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "torch_cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        report["cuda_device_name"] = torch.cuda.get_device_name(0)
    return report


def nvidia_smi_report() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {"nvidia_smi_found": False}
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "nvidia_smi_found": True,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = {
        "torch": torch_report(),
        "nvidia_smi": nvidia_smi_report(),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
