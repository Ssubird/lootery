from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.experiments.adaptive_anchor_system import run
from co_data_mingpan.data.json_io import write_json

FIXED_OUTPUT = ROOT / "reports" / "adaptive_anchor_system" / "report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Adaptive region-anchor research system")
    parser.add_argument("--output-dir", type=Path, default=FIXED_OUTPUT.parent)
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "report.json"
    payload = run(output)
    if args.publish_fixed and output.resolve() != FIXED_OUTPUT.resolve():
        write_json(FIXED_OUTPUT, payload)
    print(json.dumps({"selected": payload["selected_on_development"], "current": payload["current"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
