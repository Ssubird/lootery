#!/usr/bin/env python3
"""Retrain the ticket verifier through a responsibility-facing command."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.artifact_pointer import resolve
from co_data_mingpan.predict.pairwise_ticket_verifier import main as verifier_main

POINTER_DIR = ROOT / "reports" / "experiments" / "pointers"
POINTER_FLAGS = {
    "--base-events": "base_events",
    "--residual-memory": "residual_memory",
    "--policy-rows": "policy_rows",
}


def _with_published_inputs(argv: list[str]) -> list[str]:
    arguments = list(argv)
    for flag, component in POINTER_FLAGS.items():
        if flag in arguments:
            continue
        pointer = resolve(component, pointer_dir=POINTER_DIR, root=ROOT)
        arguments.extend((flag, str(pointer.resolved_path(root=ROOT))))
    return arguments


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    return verifier_main(_with_published_inputs(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
