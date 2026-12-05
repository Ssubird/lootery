"""Chart generation orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Mapping

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.mingpan.generator import MingpanGenerator, normalize_date


def generate_next_chart(config: AppConfig) -> Mapping[str, Any]:
    history = read_history(config)
    latest = history[0]
    next_period = str(int(str(latest["period"])) + 1)
    date_str = next_date(latest)
    chart = generator(config).generate(date_str, **generator_options(config))
    lite = lite_chart(chart, next_period, date_str, [])
    write_json(config.paths.next_chart, lite)
    return lite


def generate_full_charts(config: AppConfig, *, limit: int | None = None) -> list[Mapping[str, Any]]:
    history = read_history(config)
    existing = existing_full(config)
    existing_periods = {str(row.get("period")) for row in existing}
    rows = history[:limit] if limit is not None else history
    new_entries = [full_entry(config, row) for row in rows if str(row.get("period")) not in existing_periods]
    combined = sorted([*existing, *new_entries], key=lambda row: int(str(row["period"])))
    write_json(config.paths.generated_charts_full, combined)
    write_json(config.paths.generated_charts_lite, [lite_from_full(row) for row in combined])
    return combined


def validate_chart_inputs(config: AppConfig) -> dict[str, Any]:
    history = read_history(config)
    latest = history[0] if history else {}
    return {
        "history_rows": len(history),
        "latest_period": str(latest.get("period", "")),
        "predict_data_exists": config.paths.predict_data.exists(),
        "charts_lite_exists": config.paths.charts_lite.exists(),
        "iztro_bridge_exists": (config.paths.iztro_root / "tools" / "iztro_bridge.js").exists(),
        "iztro_lib_exists": (config.paths.iztro_root / "lib").exists(),
    }


def full_entry(config: AppConfig, row: Mapping[str, Any]) -> Mapping[str, Any]:
    date_str = normalize_history_date(row)
    chart = generator(config).generate(date_str, **generator_options(config))
    return {
        "period": str(row["period"]),
        "source": dict(row),
        "option": {"dateStr": date_str, "timeIndex": config.mingpan.time_index},
        "astrolabe": chart.get("astrolabe"),
        "horoscope": chart.get("horoscope"),
    }


def lite_from_full(row: Mapping[str, Any]) -> Mapping[str, Any]:
    source = row.get("source", {})
    chart = {"astrolabe": row.get("astrolabe", {}), "horoscope": row.get("horoscope", {})}
    date_str = str(row.get("option", {}).get("dateStr", ""))
    return lite_chart(chart, str(row["period"]), date_str, source.get("numbers", []))


def lite_chart(chart: Mapping[str, Any], period: str, date_str: str, numbers: list[int]) -> Mapping[str, Any]:
    horoscope = chart.get("horoscope", {})
    daily = horoscope.get("daily", {}) if isinstance(horoscope, Mapping) else {}
    hourly = horoscope.get("hourly", {}) if isinstance(horoscope, Mapping) else {}
    astrolabe = chart.get("astrolabe", {}) if isinstance(chart.get("astrolabe", {}), Mapping) else {}
    return {
        "period": str(period),
        "date": date_str,
        "chineseDate": astrolabe.get("chineseDate"),
        "numbers": list(numbers),
        "daily_energy": {
            "stem": daily.get("heavenlyStem"),
            "branch": daily.get("earthlyBranch"),
            "mutagen": daily.get("mutagen", []),
        },
        "hourly_energy": {
            "stem": hourly.get("heavenlyStem"),
            "branch": hourly.get("earthlyBranch"),
            "mutagen": hourly.get("mutagen", []),
        },
    }


def read_history(config: AppConfig) -> list[Mapping[str, Any]]:
    rows = read_json(config.paths.raw_history)
    if not isinstance(rows, list):
        raise TypeError(f"history must be a list: {config.paths.raw_history}")
    return rows


def existing_full(config: AppConfig) -> list[Mapping[str, Any]]:
    if not config.paths.generated_charts_full.exists():
        return []
    rows = read_json(config.paths.generated_charts_full)
    if not isinstance(rows, list):
        raise TypeError(f"full charts must be a list: {config.paths.generated_charts_full}")
    return rows


def next_date(latest: Mapping[str, Any]) -> str:
    raw = latest.get("timestamp") or latest.get("date") or latest.get("draw_date")
    date = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return (date + timedelta(days=1)).strftime("%Y-%m-%d")


def normalize_history_date(row: Mapping[str, Any]) -> str:
    for key in ("timestamp", "date", "draw_date"):
        if key in row and row[key]:
            return normalize_date(row[key])
    raise ValueError(f"missing date for period {row.get('period')}")


def generator(config: AppConfig) -> MingpanGenerator:
    return MingpanGenerator(config.paths.iztro_root)


def generator_options(config: AppConfig) -> dict[str, Any]:
    return {
        "time_index": config.mingpan.time_index,
        "gender": config.mingpan.gender,
        "calendar": config.mingpan.calendar,
        "language": config.mingpan.language,
        "astro_type": config.mingpan.astro_type,
    }
