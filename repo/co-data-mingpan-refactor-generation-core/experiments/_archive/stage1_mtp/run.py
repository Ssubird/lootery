"""Train a tiny LotteryGPT-MTP model and generate a current ranking/ticket pack.

Usage:
  python experiments/stage1_mtp/run.py --config config/keno8.sample.yaml --context-window 32 --epochs 5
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
from co_data_mingpan.data.json_io import write_json, read_json
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.models.dataset import build_sequence_samples, latest_context, samples_to_arrays
from co_data_mingpan.models.transformer_mtp import LotteryMTPConfig, train_mtp_model, predict_probabilities, rank_from_probabilities, state_dict_payload
from co_data_mingpan.sampler.ticket_sampler import portfolio_report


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


def run(config_path: str, context_window: int, mtp_steps: int, epochs: int, output_dir: Path) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(config)
    samples = build_sequence_samples(rows, context_window=context_window, mtp_steps=mtp_steps)
    arrays = samples_to_arrays(samples)
    model_config = LotteryMTPConfig(
        context_window=context_window,
        mtp_steps=mtp_steps,
        epochs=epochs,
        d_model=96,
        n_layers=2,
        n_heads=4,
        batch_size=16,
    )
    model, history = train_mtp_model(arrays, model_config)
    context = latest_context(rows, context_window=context_window)
    probabilities = predict_probabilities(model, context)
    ranking = rank_from_probabilities(probabilities, top_k=80)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    tickets = portfolio_report(probabilities, draws=draws, ticket_count=10, candidate_count=1200)

    payload = {
        "model": "LotteryGPT-MTP-v0",
        "config": model_config.__dict__,
        "history": history,
        "sample_count": len(samples),
        "top8": list(ranking[:8]),
        "top12": list(ranking[:12]),
        "top20": list(ranking[:20]),
        "probabilities": {str(index + 1): round(float(value), 6) for index, value in enumerate(probabilities)},
        "tickets": tickets,
    }
    json_path = output_dir / "stage1_mtp_prediction.json"
    meta_path = output_dir / "stage1_mtp_model_meta.json"
    write_json(json_path, payload)
    write_json(meta_path, state_dict_payload(model, history))
    return {"json": str(json_path), "meta": str(meta_path), "top12": payload["top12"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--context-window", type=int, default=32)
    parser.add_argument("--mtp-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage1_mtp")
    args = parser.parse_args(argv)
    result = run(args.config, args.context_window, args.mtp_steps, args.epochs, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
