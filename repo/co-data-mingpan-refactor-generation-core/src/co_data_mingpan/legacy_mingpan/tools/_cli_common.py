#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI 共用工具：
- 统一解析配置文件，支持按彩种自动切换；
- 提供日志/进度输出，支持写入文件。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

_LOGGER_INITIALISED = False


def resolve_config_path(config_arg: Optional[Path], lottery: Optional[str]) -> Path:
    """
    根据命令行参数判断配置文件优先级：
    1. 若显式传入 `--config` 且存在文件，则使用该文件；
    2. 若提供 `--lottery` 且存在 `configs/<lottery>.yaml`，则使用该文件；
    3. 否则回退到 `configs/default.yaml`。
    """
    if config_arg:
        config_path = config_arg.expanduser().resolve()
        if config_path.exists():
            return config_path

    if lottery:
        lottery_path = (REPO_ROOT / "configs" / f"{lottery}.yaml").resolve()
        if lottery_path.exists():
            return lottery_path

    return DEFAULT_CONFIG_PATH


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"未找到配置文件：{path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def setup_logging(log_file: Optional[Path] = None) -> None:
    """
    初始化日志系统。默认输出到控制台，如指定 `log_file` 还会写入文件。
    """
    global _LOGGER_INITIALISED
    if _LOGGER_INITIALISED:
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if log_file:
        log_path = log_file.expanduser().resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        file_handler.setFormatter(formatter)
        logging.getLogger().addHandler(file_handler)
        logging.info("日志同时写入文件：%s", log_path)

    _LOGGER_INITIALISED = True


def log_progress(message: str) -> None:
    logging.info("[进度] %s", message)
