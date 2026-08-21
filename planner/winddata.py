"""Wind series loader — 20 years of hourly mean wind speed at 100 m."""
from __future__ import annotations

import functools
import os

import pandas as pd

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIND_CSV = os.path.join(_HERE, "data", "WindData.csv")
UNITS_ROW = 1   # 0-based row holding the "[m/s]" tag — skip it


@functools.lru_cache(maxsize=1)
def load_wind(path: str = WIND_CSV) -> pd.DataFrame:
    """Hourly series with precomputed hour/dow columns. Cached per process."""
    df = pd.read_csv(path, skiprows=[UNITS_ROW])
    df.columns = ["ts", "mean"]
    df["mean"] = pd.to_numeric(df["mean"], errors="coerce")
    df["dt"] = pd.to_datetime(df["ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["dt", "mean"]).sort_values("dt").reset_index(drop=True)
    df["hour"] = df["dt"].dt.hour
    df["dow"] = df["dt"].dt.dayofweek
    return df


def wind_years(df: pd.DataFrame | None = None) -> list[int]:
    """Calendar years with a near-complete hourly record (>= 8000 h)."""
    if df is None:
        df = load_wind()
    counts = df.groupby(df["dt"].dt.year).size()
    return [int(y) for y, n in counts.items() if n >= 8000]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    w = load_wind()
    print(f"rows {len(w):,}  range {w['dt'].min()} .. {w['dt'].max()}")
    print("full years:", wind_years(w))
