#!/usr/bin/env python
"""Run focused-anchor feature-group ablation without changing production outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.experiments import anchor_feature_ablation as lab  # noqa: E402
from co_data_mingpan.anchor_pipeline import focused_anchor_model  # noqa: E402


def main() -> int:
    config = focused_anchor_model.parse_args([])
    context = focused_anchor_model.build_context(config)
    rows = [
        focused_anchor_model.build_focused_row(context, period)
        for period in focused_anchor_model.select_periods(context)
    ]
    print(json.dumps(lab.run(rows), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
