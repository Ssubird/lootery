from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTROLLED_ROOTS = (
    ROOT / "src" / "co_data_mingpan" / "evaluation",
    ROOT / "src" / "co_data_mingpan" / "experiments",
)
ALLOWED_CALLERS = {
    ROOT / "src" / "co_data_mingpan" / "evaluation" / "lockbox_gateway.py",
}
RAW_MODULE = "co_data_mingpan.evaluation.lockbox_gateway"


def test_research_code_cannot_call_raw_history_loader() -> None:
    violations = []
    for root in CONTROLLED_ROOTS:
        for path in root.rglob("*.py"):
            if path in ALLOWED_CALLERS:
                continue
            violations.extend(_violations(path))
    assert not violations, "raw history access bypasses GatedHistory:\n" + "\n".join(violations)


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    raw_aliases, module_aliases = _raw_loader_aliases(tree)
    output = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_raw_loader_call(node.func, raw_aliases, module_aliases):
            relative = path.relative_to(ROOT).as_posix()
            output.append(f"{relative}:{node.lineno}")
    return output


def _raw_loader_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    raw_aliases = set()
    module_aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == RAW_MODULE:
            for name in node.names:
                if name.name == "load_history":
                    raw_aliases.add(name.asname or name.name)
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name == RAW_MODULE:
                    module_aliases.add(name.asname or name.name.rsplit(".", 1)[-1])
    return raw_aliases, module_aliases


def _is_raw_loader_call(
    function: ast.expr,
    raw_aliases: set[str],
    module_aliases: set[str],
) -> bool:
    if isinstance(function, ast.Name):
        return function.id in raw_aliases
    return (
        isinstance(function, ast.Attribute)
        and function.attr == "load_history"
        and isinstance(function.value, ast.Name)
        and function.value.id in module_aliases
    )
