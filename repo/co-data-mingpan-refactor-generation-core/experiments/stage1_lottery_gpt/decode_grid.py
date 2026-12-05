"""Grid-search decoding parameters for a trained LotteryGPT checkpoint."""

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


def parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(value.strip()) for value in text.split(",") if value.strip())


def parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(value.strip()) for value in text.split(",") if value.strip())


def score_report(report: dict[str, object]) -> float:
    prefix = report["prefix_summary"]
    summary = report["summary"]
    return (
        float(prefix["5"]["avg"]) * 2.0
        + float(prefix["12"]["avg"]) * 1.2
        + float(summary["avg"])
        + float(prefix["5"]["ge3"]) / max(1.0, float(report["split"]["validation_size"]))
    )


def run(
    checkpoint: Path,
    config_path: str,
    output: Path,
    temperatures: tuple[float, ...],
    top_ks: tuple[int, ...],
    validation_fraction: float,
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

    rows_out: list[dict[str, object]] = []
    for temperature in temperatures:
        for top_k in top_ks:
            report = validation_report(
                model,
                rows,
                dataset,
                history=history,
                max_examples=0,
                temperature=temperature,
                top_k=top_k,
                validation_tail_limit=validation_tail_limit,
            )
            rows_out.append(
                {
                    "temperature": temperature,
                    "top_k": top_k,
                    "score": round(score_report(report), 6),
                    "summary": report["summary"],
                    "prefix_summary": report["prefix_summary"],
                    "split": report["split"],
                }
            )
    rows_out.sort(key=lambda item: float(item["score"]), reverse=True)
    payload = {
        "checkpoint": str(checkpoint),
        "validation_tail_limit": validation_tail_limit,
        "results": rows_out,
        "best": rows_out[0] if rows_out else None,
    }
    write_json(output, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperatures", default="0.7,0.8,0.9,1.0,1.1")
    parser.add_argument("--top-ks", default="1,8,12,20,32")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=120)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run(
                args.checkpoint,
                args.config,
                args.output,
                parse_floats(args.temperatures),
                parse_ints(args.top_ks),
                args.validation_fraction,
                args.validation_tail_limit,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
