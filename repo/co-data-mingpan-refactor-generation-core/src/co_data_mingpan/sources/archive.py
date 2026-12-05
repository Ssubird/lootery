"""Adapters for explicit archived report inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.sources.models import NumberSource


class ArchiveReportSource:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.payload = read_json(path)

    @property
    def target(self) -> Mapping[str, Any]:
        return self.payload["target"]

    def period(self) -> str:
        return str(self.target["period"])

    def three_line(self, key: str) -> NumberSource:
        for row in self.payload.get("three_lines", []):
            if row.get("key") == key:
                return NumberSource.create(
                    name=f"{key}_line",
                    family="three_line",
                    period=self.period(),
                    ranked_numbers=row["pool12"],
                )
        raise KeyError(f"missing three line: {key}")

    def residual_reference(self) -> NumberSource:
        rows = self.payload.get("recommendations", {}).get("best_reference_pool12", [])
        for row in rows:
            if row.get("source") == "residual":
                return NumberSource.create(
                    name="residual_attention_reference",
                    family="residual",
                    period=self.period(),
                    ranked_numbers=row["ticket"]["pool12"],
                )
        return self.residual_experiment()

    def residual_experiment(self) -> NumberSource:
        for row in self.payload.get("experiment_lines", []):
            if row.get("source") == "residual_attention":
                return NumberSource.create(
                    name="residual_attention_line",
                    family="residual",
                    period=self.period(),
                    ranked_numbers=row["ticket"]["pool12"],
                )
        raise KeyError("missing residual_attention line")

    def line_metric(self, key: str) -> Mapping[str, Any]:
        for row in self.payload.get("three_lines", []):
            if row.get("key") == key:
                return row.get("validation", {})
        return {}

    def residual_metric(self) -> Mapping[str, Any]:
        for row in self.payload.get("experiment_lines", []):
            if row.get("source") == "residual_attention":
                return row.get("pool12_metric", {})
        for row in self.payload.get("recommendations", {}).get("best_reference_pool12", []):
            if row.get("source") == "residual":
                return row.get("pool12_metric", {})
        return {}
