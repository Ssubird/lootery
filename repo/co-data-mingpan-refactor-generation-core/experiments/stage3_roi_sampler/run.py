"""Build ROI-aware play plans from a prediction JSON.

Example:
  python experiments/stage3_roi_sampler/run.py \
    --config config/keno8.sample.yaml \
    --prediction-json reports/experiments/stage1_mla_mtp/stage1_mla_mtp_prediction.json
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
from co_data_mingpan.evaluation.roi import random_expected_value
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan


def _probabilities_from_prediction(path: Path) -> list[float]:
    payload = read_json(path)
    probs = payload.get("probabilities")
    if not isinstance(probs, dict):
        raise TypeError("prediction JSON must contain a probabilities object keyed by 1..80")
    return [float(probs[str(index)]) for index in range(1, 81)]


def run(config_path: str, prediction_json: Path, multiplier: int, output_dir: Path) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    probabilities = _probabilities_from_prediction(prediction_json)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    plan = build_default_play_plan(
        probabilities,
        draws=draws,
        config=PlayPlanConfig(multiplier=multiplier, single_count=12, candidate_count=4000),
    )
    plan["random_reference"] = random_expected_value("xuan5", multiplier)
    plan["source_prediction_json"] = str(prediction_json)
    path = output_dir / "stage3_roi_play_plan.json"
    write_json(path, plan)
    return {
        "json": str(path),
        "single_total_stake": plan["singles"]["total_stake"],
        "dantuo_total_stake": plan["dantuo"]["total_stake"],
        "first_single": plan["singles"]["tickets"][0]["numbers"] if plan["singles"]["tickets"] else [],
        "dantuo": {"dan": plan["dantuo"]["dan"], "tuo": plan["dantuo"]["tuo"], "bets": plan["dantuo"]["expanded_bet_count"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--prediction-json", type=Path, required=True)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage3_roi_sampler")
    args = parser.parse_args(argv)
    result = run(args.config, args.prediction_json, args.multiplier, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
