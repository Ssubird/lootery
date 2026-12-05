"""The PROJECT model's building blocks as causal per-number signals.

The project's 命盘线 / 数据线 (src/co_data_mingpan/sources/native.py) are weighted sums of:
  * how often each number came out on earlier days sharing today's 日干 / 日支 / 时干 / 时支 /
    四化星 (the 命盘 "same energy" statistics),
  * window frequency and a linearly weighted last-24-draws momentum.
Here each block is exposed on its own (rate among PRIOR draws only), so the weights the
project fixes by hand can be searched, re-fitted by stage, or fed to any learner.
Row t describes the state before draw t.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core")
SCALAR = (("daily_energy", "stem", "同日干"), ("daily_energy", "branch", "同日支"),
          ("hourly_energy", "stem", "同时干"), ("hourly_energy", "branch", "同时支"))
MUTAGEN = (("daily_energy", "同日四化"), ("hourly_energy", "同时四化"))
PRIOR_HITS, PRIOR_DRAWS = 5.0, 20.0          # shrink every conditional rate towards 0.25


def load_rows() -> list[dict]:
    """Settled rows of the project's predict data (period, date, numbers, energies), oldest first."""
    rows = json.loads((REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8"))
    return sorted((r for r in rows if r.get("numbers")), key=lambda r: int(r["period"]))


def draws_matrix(rows: list[dict]) -> np.ndarray:
    mat = np.zeros((len(rows), 80))
    for i, r in enumerate(rows):
        mat[i, np.array(r["numbers"]) - 1] = 1
    return mat


def _conditional_rates(mat: np.ndarray, keys_per_draw: list[list]) -> np.ndarray:
    """Rate of each number among prior draws that share any of this draw's keys."""
    out = np.full(mat.shape, 0.25)
    store: dict = {}
    for t, keys in enumerate(keys_per_draw):
        count, matches = np.zeros(80), 0
        for key in keys:
            if key in store:
                count, matches = count + store[key][0], matches + store[key][1]
        out[t] = (count + PRIOR_HITS) / (matches + PRIOR_DRAWS)
        for key in keys:                                  # only now add draw t
            entry = store.setdefault(key, [np.zeros(80), 0])
            entry[0] = entry[0] + mat[t]
            entry[1] += 1
    return out


def energy_components(mat: np.ndarray, rows: list[dict]) -> dict[str, np.ndarray]:
    out = {}
    for block, field, name in SCALAR:
        out[name] = _conditional_rates(mat, [[r[block].get(field)] for r in rows])
    for block, name in MUTAGEN:
        out[name] = _conditional_rates(mat, [sorted(set(r[block].get("mutagen") or [])) for r in rows])
    return out


def frequency_components(mat: np.ndarray) -> dict[str, np.ndarray]:
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
    out = {}
    for L in (30, 60, 120, 240):
        f = np.full((T, 80), 0.25)
        f[L:] = (cs[L:T] - cs[:T - L]) / L
        out[f"近{L}期频率"] = f
    lin = np.zeros((T, 80))
    for dist in range(1, 25):
        lin[dist:] += (25 - dist) * mat[:T - dist]
    out["近24期线性加权"] = lin / 300.0
    return out


def calendar_components(mat: np.ndarray, dates: list) -> dict[str, np.ndarray]:
    """Same idea as the 命盘 blocks with plain calendar keys (weekday / day of month / month)."""
    return {
        "同星期几": _conditional_rates(mat, [[d.weekday()] for d in dates]),
        "同日号": _conditional_rates(mat, [[d.day] for d in dates]),
        "同月份": _conditional_rates(mat, [[d.month] for d in dates]),
    }


def components(mat: np.ndarray, rows: list[dict], dates: list | None = None) -> dict[str, np.ndarray]:
    out = {**energy_components(mat, rows), **frequency_components(mat)}
    if dates is not None:
        out.update(calendar_components(mat, dates))
    return out
