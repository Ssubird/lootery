from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.experiments.adaptive_anchor_validation import run
from co_data_mingpan.data.json_io import write_json

FIXED_OUTPUT = ROOT / "reports" / "adaptive_anchor_validation" / "report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate adaptive anchors on multiple temporal scales")
    parser.add_argument("--adaptive", type=Path, default=ROOT / "reports" / "adaptive_anchor_system" / "report.json")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "adaptive_anchor_validation")
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    payload = run(args.adaptive, args.history, args.output_dir / "report.json")
    if args.publish_fixed and (args.output_dir / "report.json").resolve() != FIXED_OUTPUT.resolve():
        write_json(FIXED_OUTPUT, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
