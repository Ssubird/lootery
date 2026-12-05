"""Validate a LotteryGPT checkpoint on the contiguous tail split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.models.lottery_gpt import build_gpt_dataset, load_checkpoint, validation_report


def run(
    checkpoint: Path,
    config_path: str,
    output: Path,
    validation_fraction: float,
    temperature: float,
    top_k: int,
    max_examples: int,
    validation_tail_limit: int | None,
) -> dict[str, object]:
    config = load_config(config_path)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    model, history = load_checkpoint(checkpoint)
    dataset = build_gpt_dataset(rows, model.config)
    if "train_size" not in history:
        history["train_size"] = len(dataset) - max(1, int(round(len(dataset) * validation_fraction)))
    report = validation_report(
        model,
        rows,
        dataset,
        history=history,
        max_examples=max_examples,
        temperature=temperature,
        top_k=top_k,
        validation_tail_limit=validation_tail_limit,
    )
    report["checkpoint"] = str(checkpoint)
    report["history"] = history
    write_json(output, report)
    return {
        "output": str(output),
        "summary": report["summary"],
        "prefix_summary": report["prefix_summary"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--validation-tail-limit", type=int)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run(
                args.checkpoint,
                args.config,
                args.output,
                args.validation_fraction,
                args.temperature,
                args.top_k,
                args.max_examples,
                args.validation_tail_limit,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
