"""Build a small explainable MoE ranking from sources, statistics and optional MTP probabilities."""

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
from co_data_mingpan.models.experts import build_default_experts
from co_data_mingpan.models.moe import build_moe_source, fuse_experts
from co_data_mingpan.sampler.ticket_sampler import portfolio_report
from co_data_mingpan.sources.source_set import build_source_set


def _load_mtp_probs(path: Path | None):
    if not path or not path.exists():
        return None
    payload = read_json(path)
    probs = payload.get("probabilities") if isinstance(payload, dict) else None
    if not isinstance(probs, dict):
        return None
    return [float(probs[str(index)]) for index in range(1, 81)]


def run(config_path: str, output_dir: Path, mtp_path: Path | None = None) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    current_sources = ()
    source_error = None
    try:
        source_set = build_source_set(config)
        current_sources = source_set.current
    except Exception as exc:
        source_error = f"{type(exc).__name__}: {exc}"
    mtp_probs = _load_mtp_probs(mtp_path)
    experts = build_default_experts(draws, current_sources=current_sources, mtp_probabilities=mtp_probs)
    result = fuse_experts(experts)
    target_period = current_sources[0].period if current_sources else (str(int(draws[-1].period) + 1) if draws else "")
    source = build_moe_source(target_period, experts)
    tickets = portfolio_report(result.probabilities, draws=draws, ticket_count=10, candidate_count=1500)
    payload = {
        "model": "Lottery-MoE-v0",
        "period": source.period,
        "source_build_error": source_error,
        "expert_count": len(experts),
        "weights": dict(result.weights),
        "top8": list(result.ranking[:8]),
        "top12": list(result.ranking[:12]),
        "top20": list(result.ranking[:20]),
        "tickets": tickets,
    }
    json_path = output_dir / "stage2_moe_prediction.json"
    write_json(json_path, payload)
    return {"json": str(json_path), "top12": payload["top12"], "source_build_error": source_error}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage2_moe")
    parser.add_argument("--mtp-path", type=Path)
    args = parser.parse_args(argv)
    result = run(args.config, args.output_dir, args.mtp_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
