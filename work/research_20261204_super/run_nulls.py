"""Parallel runner for 32 complete fair-draw null histories of the Super-Composite pipeline.

Every null history (seeds 4000..4031) regenerates 20-of-80 draws + exit orders, rebuilds native
Mingpan/Data lines & isotonic calibration, rebuilds all 56 features, retrains TemporalSetOrderNet
(Plackett-Luce + Set NLL + SPO + TTA), True BOCPD, Multi-Scale TTA Ridge, Home 3+2+1 Joint Synergy,
Non-Monotone Pick-10 Optimizer, and Super-Composite Meta-Aggregation!
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent / ".venv" / "Scripts" / "python.exe")
CFG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SEEDS = list(range(4000, 4000 + int(CFG["null_histories"])))


def run_one(seed: int) -> tuple[int, float, str]:
    dest = HERE / "nulls" / f"seed_{seed}.json"
    exp_proto = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
    exp_src = hashlib.sha256((HERE / "super_experiment.py").read_bytes()).hexdigest()
    if dest.exists():
        try:
            d = json.loads(dest.read_text(encoding="utf-8"))
            if d.get("protocol_sha256") == exp_proto and d.get("source_sha256") == exp_src:
                return seed, float(d.get("seconds", 0.0)), "cached"
        except Exception:
            pass
    t0 = time.time()
    proc = subprocess.run(
        [PY, str(HERE / "super_experiment.py"), "--null-seed", str(seed), "--threads", "2"],
        capture_output=True, text=True, check=True
    )
    return seed, time.time() - t0, proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"


def main() -> None:
    t0 = time.time()
    (HERE / "nulls").mkdir(exist_ok=True)
    # 16 logical CPUs -> 6 parallel processes x 2 threads each = 12 threads, fast and responsive
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_one, s): s for s in SEEDS}
        for fut in concurrent.futures.as_completed(futs):
            seed, sec, msg = fut.result()
            done += 1
            print(f"[{done}/{len(SEEDS)}] {msg} (wall={time.time() - t0:.1f}s)", flush=True)
    print(f"Completed all {len(SEEDS)} full-pipeline null histories in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
