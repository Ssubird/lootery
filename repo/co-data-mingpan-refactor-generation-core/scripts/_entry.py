"""Helpers for thin CLI entry scripts."""

from __future__ import annotations


def prepend_global_args(command: str, args: list[str]) -> list[str]:
    if len(args) >= 2 and args[0] == "--config":
        return [args[0], args[1], command, "--game", "keno8", *args[2:]]
    return [command, "--game", "keno8", *args]
