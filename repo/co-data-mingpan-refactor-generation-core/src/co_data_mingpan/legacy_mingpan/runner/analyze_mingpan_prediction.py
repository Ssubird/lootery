#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze the current mingpan prediction dataset."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from mingpan_analysis_core import AnalysisOptions, analyze_records, format_markdown
from mingpan_chart_loader import load_full_chart_records
from mingpan_data_utils import DEFAULT_CORE_SIZE, DEFAULT_POOL_SIZE, DEFAULT_TARGET_INDEX
from mingpan_meihua import attach_meihua_tags
from mingpan_theory import THEORY_TAG_FIELD, attach_theory_tags, chart_tags


PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_GAME = "keno8"


def default_data_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "predict" / f"{game}_predict_data.json"


def default_full_charts_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "full" / f"{game}_charts_full.json"


def default_interim_charts_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "interim" / f"{game}_charts.json"


def default_report_paths(game: str) -> dict[str, Path]:
    output_dir = PROJECT_ROOT / "reports" / "mingpan_prediction"
    return {
        "json": output_dir / f"{game}_prediction.json",
        "md": output_dir / f"{game}_prediction.md",
    }


def load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError(f"prediction data must be a list: {path}")
    return payload


def attach_prediction_theory(
    records: Sequence[dict[str, Any]],
    full_records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    history = records[:-1]
    target = dict(records[-1])
    tagged_history = attach_theory_tags(history, full_records)
    target[THEORY_TAG_FIELD] = chart_tags(generate_target_full_chart(target))
    return attach_meihua_tags([*tagged_history, target])


def generate_target_full_chart(target: dict[str, Any]) -> dict[str, Any]:
    from iztro.tools.gen_mingpan import get_mingpan

    date = target.get("date")
    if not date:
        raise ValueError(f"target {target.get('period')} missing date")
    chart = get_mingpan(
        date,
        time_index=11,
        gender="male",
        calendar="solar",
        is_leap=False,
        fix_leap=True,
        language="zh-CN",
        astro_type="heaven",
        config=None,
    )
    return {"period": target.get("period"), **chart}


def write_outputs(result: dict[str, Any], paths: dict[str, Path]) -> None:
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["md"].write_text(format_markdown(result), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze Keno8 mingpan prediction data.")
    parser.add_argument("--game", default=DEFAULT_GAME)
    parser.add_argument("--data", type=Path, help="Default: dataset/predict/<game>_predict_data.json")
    parser.add_argument("--full-charts", type=Path, help="Default: dataset/full/<game>_charts_full.json")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--target-index", type=int, default=DEFAULT_TARGET_INDEX)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--core-size", type=int, default=DEFAULT_CORE_SIZE)
    return parser


def build_options(args: argparse.Namespace) -> AnalysisOptions:
    return AnalysisOptions(
        game=args.game,
        pool_size=args.pool_size,
        core_size=args.core_size,
        target_index=args.target_index,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_path = (args.data or default_data_path(args.game)).resolve()
    full_path = (args.full_charts or default_full_charts_path(args.game)).resolve()
    interim_path = default_interim_charts_path(args.game).resolve()
    defaults = default_report_paths(args.game)
    output_paths = {
        "json": (args.output_json or defaults["json"]).resolve(),
        "md": (args.output_md or defaults["md"]).resolve(),
    }
    full_records = load_full_chart_records(full_path, interim_path)
    records = attach_prediction_theory(load_records(data_path), full_records)
    result = analyze_records(records, build_options(args))
    write_outputs(result, output_paths)
    print_result(result=result, output_paths=output_paths)
    return 0


def print_result(*, result: dict[str, Any], output_paths: dict[str, Path]) -> None:
    play = result["play_suggestions"]
    dantuo = play["dantuo"]
    print(f"[OK] analysis: {output_paths['json']}")
    print(f"[OK] report: {output_paths['md']}")
    print(f"[RESULT] core: {result['core_numbers']}")
    print(f"[RESULT] pick5: {play['pick5']['numbers']}")
    print(f"[RESULT] dantuo: dan={dantuo['dan']} tuo={dantuo['tuo']}")
    print(f"[RESULT] pool15: {result['pool15']}")


if __name__ == "__main__":
    raise SystemExit(main())
