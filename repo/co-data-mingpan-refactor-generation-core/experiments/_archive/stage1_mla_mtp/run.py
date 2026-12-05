"""Train MLA-lite MTP model and build Xuan5 ROI-aware play plans.

Example:
  python experiments/stage1_mla_mtp/run.py \
    --config config/keno8.sample.yaml \
    --context-window 64 --mtp-steps 3 --epochs 10 --profile balanced
"""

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
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.evaluation.mtp_validation import build_mtp_validation_report
from co_data_mingpan.evaluation.roi import random_expected_value
from co_data_mingpan.models.dataset import build_sequence_samples, latest_context, samples_to_arrays
from co_data_mingpan.models.input_output import format_model_output
from co_data_mingpan.models.latent_history import (
    inspect_latent_state,
    model_card,
    predict_probabilities,
    profile_3060ti_config,
    rank_from_probabilities,
    save_checkpoint,
    train_mla_mtp_model,
)
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan


def _load_rows(config) -> list[dict]:
    path = config.paths.predict_data
    if path.exists():
        data = read_json(path)
    else:
        fallback = config.root / "data" / "sample" / "keno8_predict_data.sample.json"
        data = read_json(fallback)
    if not isinstance(data, list):
        raise TypeError("predict data must be a list")
    return data


def run(
    config_path: str,
    context_window: int,
    mtp_steps: int,
    epochs: int,
    profile: str,
    multiplier: int,
    output_dir: Path,
    validation_fraction: float = 0.2,
    validation_report_limit: int = 20,
    validation_block_size: int = 40,
) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(config)
    samples = build_sequence_samples(rows, context_window=context_window, mtp_steps=mtp_steps)
    arrays = samples_to_arrays(samples)
    model_config = profile_3060ti_config(
        context_window=context_window,
        mtp_steps=mtp_steps,
        epochs=epochs,
        profile=profile,
    )
    model, history = train_mla_mtp_model(arrays, model_config, validation_fraction=validation_fraction)
    context = latest_context(rows, context_window=context_window)
    probabilities = predict_probabilities(model, context)
    ranking = rank_from_probabilities(probabilities, top_k=80)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    play_plan = build_default_play_plan(
        probabilities,
        draws=draws,
        config=PlayPlanConfig(multiplier=multiplier, single_count=10, candidate_count=2500),
    )
    latent = inspect_latent_state(model, context)
    payload = format_model_output(
        probabilities,
        ranking,
        tickets=play_plan,
        metadata={
            "model": "LotteryMLA-Lite-MTP-v1",
            "profile": profile,
            "sample_count": len(samples),
            "context_window": context_window,
            "mtp_steps": mtp_steps,
            "latent_state": latent,
            "random_xuan5_ev": random_expected_value("xuan5", multiplier),
        },
    )
    payload["history"] = history
    validation_report = build_mtp_validation_report(
        model,
        rows,
        samples,
        train_size=int(history["train_size"]),
        context_window=context_window,
        max_examples=validation_report_limit,
        block_size=validation_block_size,
    )
    payload["validation_summary"] = validation_report["summary"]
    json_path = output_dir / "stage1_mla_mtp_prediction.json"
    card_path = output_dir / "stage1_mla_mtp_model_card.json"
    ckpt_path = output_dir / "stage1_mla_mtp_model.pt"
    validation_path = output_dir / "stage1_mla_mtp_validation_report.json"
    write_json(json_path, payload)
    write_json(card_path, model_card(model, history))
    write_json(validation_path, validation_report)
    save_checkpoint(ckpt_path, model, history)
    return {
        "json": str(json_path),
        "model_card": str(card_path),
        "checkpoint": str(ckpt_path),
        "validation_report": str(validation_path),
        "validation_summary": validation_report["summary"],
        "top12": payload["top12"],
        "xuan5_first_ticket": payload["tickets"]["singles"]["tickets"][0]["numbers"] if payload["tickets"]["singles"]["tickets"] else [],
        "latent_state": latent,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--context-window", type=int, default=64)
    parser.add_argument("--mtp-steps", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--profile", choices=["tiny", "balanced", "large"], default="balanced")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-report-limit", type=int, default=20)
    parser.add_argument("--validation-block-size", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage1_mla_mtp")
    args = parser.parse_args(argv)
    result = run(
        args.config,
        args.context_window,
        args.mtp_steps,
        args.epochs,
        args.profile,
        args.multiplier,
        args.output_dir,
        args.validation_fraction,
        args.validation_report_limit,
        args.validation_block_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
