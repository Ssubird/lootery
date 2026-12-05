from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.experiments.adaptive_anchor_portfolio import run

FIXED_OUTPUT = ROOT / "reports" / "adaptive_anchor_portfolio" / "report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimize center and offset anchor ticket pair")
    parser.add_argument("--deep", type=Path, default=ROOT / "reports" / "deep_anchor_residual" / "report.json")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--output-dir", type=Path, default=FIXED_OUTPUT.parent)
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "report.json"
    payload = run(args.deep, args.history, output)
    if args.publish_fixed and output.resolve() != FIXED_OUTPUT.resolve():
        write_json(FIXED_OUTPUT, payload)
    print(json.dumps({"selected": payload["selected_on_development"], "held_out": payload["held_out"], "current": payload["current"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
