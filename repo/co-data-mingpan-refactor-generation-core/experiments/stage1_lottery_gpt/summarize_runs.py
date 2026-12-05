"""Summarize LotteryGPT experiment reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validation_row(name: str, path: Path) -> dict[str, Any]:
    data = read_json(path)
    return {
        "name": name,
        "path": str(path),
        "summary": data["summary"],
        "prefix_avg": {
            cut: data["prefix_summary"][cut]["avg"]
            for cut in sorted(data["prefix_summary"], key=int)
        },
        "generation": data.get("generation"),
        "split": data.get("split"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", action="append", nargs=2, metavar=("NAME", "PATH"), default=[])
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--cuda-doctor", type=Path)
    args = parser.parse_args(argv)
    payload: dict[str, Any] = {
        "validations": [validation_row(name, Path(path)) for name, path in args.validation],
    }
    if args.grid:
        grid = read_json(args.grid)
        payload["decode_grid_best"] = grid.get("best")
        payload["decode_grid_path"] = str(args.grid)
    if args.cuda_doctor:
        payload["cuda_doctor"] = read_json(args.cuda_doctor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
