from __future__ import annotations

import importlib.util
import site
import sys
from pathlib import Path


def main() -> int:
    expected_prefix = Path(__file__).resolve().parents[1] / ".venv"
    if Path(sys.prefix).resolve() != expected_prefix.resolve():
        raise RuntimeError(f"unexpected environment prefix: {sys.prefix}")
    if site.ENABLE_USER_SITE:
        raise RuntimeError("project venv unexpectedly enables the user site-packages")
    if importlib.util.find_spec("pyarrow") is not None:
        raise RuntimeError("project venv unexpectedly contains pyarrow")
    print(f"Project environment ready: {sys.executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
