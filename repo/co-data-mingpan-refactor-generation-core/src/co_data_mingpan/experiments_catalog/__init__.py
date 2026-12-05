"""Declarative experiment catalog + runner (改造计划 B5)."""
from co_data_mingpan.experiments_catalog.catalog import (
    CATALOG,
    ExperimentSpec,
    kinds,
    spec_for,
)
from co_data_mingpan.experiments_catalog.runner import build_command

__all__ = ["CATALOG", "ExperimentSpec", "kinds", "spec_for", "build_command"]
