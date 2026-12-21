"""Date parts and cyclical features against pandas' ``dt`` accessor: times in seconds on both sides of 1970, ISO texts
with offsets, and the sine and cosine of each periodic part; and the cyclical encoder of plain periodic columns against
numpy's sine and cosine."""

import numpy as np
import pandas as pd
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng

REFERENCE: dict[str, str] = {"pandas": pd.__version__}

PARTS = ["year", "quarter", "month", "day", "dayOfWeek", "dayOfYear", "hour", "minute", "second"]


def parts_of(seconds: FloatArray) -> pd.DataFrame:
    """Every part of each time, by pandas."""
    at = pd.Series(pd.to_datetime(seconds.astype(np.int64), unit="s")).dt
    return pd.DataFrame(
        {
            "year": at.year,
            "quarter": at.quarter,
            "month": at.month,
            "day": at.day,
            "dayOfWeek": at.dayofweek,
            "dayOfYear": at.dayofyear,
            "hour": at.hour,
            "minute": at.minute,
            "second": at.second,
        }
    )


def phases_of(seconds: FloatArray) -> pd.DataFrame:
    """Where each periodic part lies in its cycle, in [0, 1)."""
    at = pd.Series(pd.to_datetime(seconds.astype(np.int64), unit="s")).dt
    return pd.DataFrame(
        {
            "quarter": (at.quarter - 1) / 4,
            "month": (at.month - 1) / 12,
            "day": (at.day - 1) / at.days_in_month,
            "dayOfWeek": at.dayofweek / 7,
            "dayOfYear": (at.dayofyear - 1) / np.where(at.is_leap_year, 366, 365),
            "hour": at.hour / 24,
            "minute": at.minute / 60,
            "second": at.second / 60,
        }
    )


def cases() -> list[Case]:
    g = rng(99)
    # From 1801 to 2199, with the ends of months and years and the leap days that rules turn on.
    random = g.integers(-5_333_000_000, 7_258_000_000, size=60)
    edges = [
        "1899-12-31 23:59:59",
        "1900-02-28 12:00:00",
        "1900-03-01 00:00:00",
        "1969-12-31 23:59:59",
        "1970-01-01 00:00:00",
        "2000-02-29 06:30:15",
        "2100-03-01 00:00:00",
        "2024-12-31 23:00:00",
    ]
    fixed = np.array(edges, dtype="datetime64[s]").astype(np.int64)
    seconds = np.concatenate([random, fixed]).astype(np.float64)
    x = seconds[:, None]
    parts = parts_of(seconds)
    phases = phases_of(seconds)
    cycle: list[FloatArray] = []
    for name in PARTS:
        if name == "year":
            cycle.append(parts[name].to_numpy(dtype=np.float64))
        else:
            angle = 2 * np.pi * phases[name].to_numpy(dtype=np.float64)
            cycle.extend([np.sin(angle), np.cos(angle)])
    texts = [
        "2011-01-01",
        "2026-12-17T18:30",
        "1969-07-20 20:17:40",
        "2000-02-29T23:59:59.999Z",
        "2024-03-10T01:30:00+02:00",
        "2024-03-10T01:30:00-0730",
    ]
    stamps = pd.to_datetime(texts, utc=True, format="ISO8601").tz_convert(None)
    days = stamps.to_numpy().astype("datetime64[ms]").astype(np.int64) / 86_400_000
    return [
        case("parts/all", "parts", [x], {"transform": parts[PARTS].to_numpy(dtype=np.float64)}),
        case("parts/cyclical", "cyclical_parts", [x], {"transform": np.column_stack(cycle)}, atol=1e-12),
        case("iso/days", "iso", [], {"days": days}, texts=";".join(texts)),
        cyclical_columns(g),
    ]


def cyclical_columns(g: np.random.Generator) -> Case:
    """The cyclical encoder on plain columns: an hour (period 24), a weekday (7), a bearing (360) and a column left as
    it is; each periodic value goes to numpy's sine and cosine of 2 pi v / P, its two columns in place of its one."""
    x = np.column_stack(
        [g.uniform(0, 48, 20), g.integers(0, 7, 20).astype(np.float64), g.uniform(-360, 720, 20), g.normal(size=20)]
    )
    periods: list[float | None] = [24.0, 7.0, 360.0, None]
    columns: list[FloatArray] = []
    for j, period in enumerate(periods):
        if period is None:
            columns.append(x[:, j])
        else:
            angle = 2 * np.pi * x[:, j] / period
            columns.extend([np.sin(angle), np.cos(angle)])
    return case(
        "cyclical/columns", "cyclical", [x], {"transform": np.column_stack(columns)}, atol=1e-12, periods=periods
    )
