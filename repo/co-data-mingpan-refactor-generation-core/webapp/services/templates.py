"""Jinja2 模板单例 + 全局 helper 注册。

替代各个 routes 各自 `Jinja2Templates(...)`，把
`term / tcn / ttip / now` 一次性挂到全局，
让所有模板里直接 `{{ tcn('verifier_score') }}` 即可。
"""
from __future__ import annotations

from fastapi.templating import Jinja2Templates

from webapp.config import TEMPLATES_DIR
from webapp.services import i18n


_templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
_templates.env.globals.update(
    term=i18n.term,
    tcn=i18n.tcn,
    ttip=i18n.ttip,
)


def get_templates() -> Jinja2Templates:
    """所有 routes 共享同一个 Jinja env，避免重复挂载 globals。"""
    return _templates
