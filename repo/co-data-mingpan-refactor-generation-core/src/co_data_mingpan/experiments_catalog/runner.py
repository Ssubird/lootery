"""Interpret an ExperimentSpec into a concrete subprocess command (改造计划 B5).

Thin by design: the only logic is appending ``--output-dir`` for specs that write a
per-task run dir. This is what replaced task_queue._build_command's 86-line if-elif
dispatch (cyclomatic complexity now ~2).
"""
from __future__ import annotations

import sys

from co_data_mingpan.experiments_catalog.catalog import ExperimentSpec


def build_command(spec: ExperimentSpec, output_dir: str | None) -> list[str]:
    """Concrete command for a task.

    Raises ``RuntimeError`` if a run-dir-writing spec lacks ``output_dir`` — matching
    the old guard, never silently running without it (诚实红线 G8).
    """
    cmd = list(spec.cmd)
    if cmd and cmd[0] == "python":
        cmd[0] = sys.executable
    if spec.writes_runs_dir:
        if not output_dir:
            raise RuntimeError(f"{spec.kind} task missing output_dir")
        cmd += ["--output-dir", output_dir]
    return cmd
