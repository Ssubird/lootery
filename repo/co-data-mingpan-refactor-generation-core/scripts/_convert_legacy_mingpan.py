"""一次性转换脚本：把 legacy_mingpan/ 下从 gemini_action_predict 复制过来的 .py
文件改造成 co-llm 内部模块。

转换内容：
1. PROJECT_ROOT = parents[1] -> parents[4]（让 .py 指向 co-llm 仓根）
2. dataset/* -> data/*（co-llm 用 data/ 不是 dataset/）
3. 文件顶部注入 sys.path（legacy_mingpan/runner 和 core），让原 sibling import 仍能 resolve
4. iztro 路径硬编码替换为 co-llm vendor/iztro

跑一次即可。不要把这个脚本本身改了再跑（幂等检查：检测到 _LEGACY_MINGPAN_BOOTSTRAP_DONE 就跳过）。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # co-llm/
LEGACY_DIR = ROOT / "src" / "co_data_mingpan" / "legacy_mingpan"

BOOTSTRAP_MARKER = "_LEGACY_MINGPAN_BOOTSTRAP_DONE"

# sys.path 注入片段：所有 runner / core .py 文件顶部加上，这样原 `from mingpan_xxx import` 还能 resolve
BOOTSTRAP_SNIPPET = '''import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True

'''


def _convert_file(path: Path) -> tuple[bool, str]:
    """Return (modified, reason)."""
    text = path.read_text(encoding="utf-8")
    if BOOTSTRAP_MARKER in text:
        return (False, "already_bootstrapped")
    original = text

    # 1) PROJECT_ROOT depth: scripts 原来在 gemini/scripts/，parents[1]=gemini 仓根
    #    co-llm 这里文件在 co-llm/src/co_data_mingpan/legacy_mingpan/{runner|core|tools}/
    #    要让 PROJECT_ROOT 指向 co-llm 仓根需要 parents[4]
    text = re.sub(
        r"PROJECT_ROOT\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[1\]",
        "PROJECT_ROOT = Path(__file__).resolve().parents[4]",
        text,
    )
    text = re.sub(
        r"REPO_ROOT\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[1\]",
        "REPO_ROOT = Path(__file__).resolve().parents[4]",
        text,
    )
    # tools/_cli_common.py 用 parents[1]，从 tools/ 出发 parents[1]=gemini 根 → 也要变 parents[4]
    # 但 update_history / update_charts 在 tools/ 也用 parents[1]，同处理

    # 2) dataset → data 路径修正（仅作用于 Path 字符串）
    text = re.sub(r'"dataset"\s*/\s*"raw"', '"data" / "raw"', text)
    text = re.sub(r'"dataset"\s*/\s*"full"', '"data" / "full"', text)
    text = re.sub(r'"dataset"\s*/\s*"interim"', '"data" / "interim"', text)
    text = re.sub(r'"dataset"\s*/\s*"predict"', '"data" / "predict"', text)
    # 也兼容字符串形式 "dataset/raw"
    text = text.replace('"dataset/raw"', '"data/raw"')
    text = text.replace('"dataset/full"', '"data/full"')
    text = text.replace('"dataset/interim"', '"data/interim"')
    text = text.replace('"dataset/predict"', '"data/predict"')

    # 3) iztro_root 硬编码替换
    text = re.sub(
        r'"iztro"\s*/\s*"tools"',
        '"vendor" / "iztro" / "tools"',
        text,
    )

    # 4) 注入 sys.path bootstrap（放在 from __future__ import 之后的第一行 import 块前）
    #    简单做法：放在所有 import 之前；放到 from __future__ 紧跟一行
    if "from __future__ import" in text:
        text = re.sub(
            r"(from __future__ import [^\n]+\n)",
            r"\1\n" + BOOTSTRAP_SNIPPET,
            text,
            count=1,
        )
    else:
        # 没有 __future__，直接放到文件开头
        text = BOOTSTRAP_SNIPPET + text

    if text == original:
        return (False, "no_diff")

    path.write_text(text, encoding="utf-8")
    return (True, "converted")


def main() -> None:
    targets: list[Path] = []
    for sub in ("runner", "core", "tools"):
        sub_dir = LEGACY_DIR / sub
        if sub_dir.exists():
            targets.extend(sorted(sub_dir.glob("*.py")))
    # 不动 __init__.py
    targets = [p for p in targets if p.name != "__init__.py"]

    stats = {"converted": 0, "already_bootstrapped": 0, "no_diff": 0}
    for path in targets:
        modified, reason = _convert_file(path)
        stats[reason] = stats.get(reason, 0) + 1
        flag = "+" if modified else "."
        print(f"  {flag} {path.relative_to(LEGACY_DIR)}  ({reason})")
    print()
    for key, val in stats.items():
        print(f"  {key}: {val}")
    print(f"  total: {sum(stats.values())}")


if __name__ == "__main__":
    main()
