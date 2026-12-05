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
from co_data_mingpan.experiments.randomness_aware_source_audit import run

FIXED_OUTPUT = ROOT / "reports" / "randomness_aware_source_audit" / "report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Keno8 sources against the random null")
    parser.add_argument("--output-dir", type=Path, default=FIXED_OUTPUT.parent)
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "report.json"
    payload = run(output)
    if args.publish_fixed and output.resolve() != FIXED_OUTPUT.resolve():
        write_json(FIXED_OUTPUT, payload)
    print(json.dumps({"selection": payload["selection"], "current": payload["current"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
