"""FRED macro series, aligned to trading sessions and lagged by their publication delay."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
import requests

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"


def fetch_series(series_id: str) -> pd.Series:
    key = os.environ.get("FRED_API_KEY")
    if key:
        r = requests.get(
            FRED_API, params={"series_id": series_id, "api_key": key, "file_type": "json"}, timeout=60
        )
        r.raise_for_status()
        obs = pd.DataFrame(r.json()["observations"])
        s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values, index=pd.to_datetime(obs["date"]))
    else:
        r = requests.get(FRED_CSV.format(sid=series_id), timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna().rename(series_id)


def load_macro_raw(series: list[str], cache_dir: str | Path, refresh: bool = True) -> pd.DataFrame:
    cache = Path(cache_dir) / "fred.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    df = pd.concat([fetch_series(s) for s in series], axis=1).sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    df.to_parquet(tmp)
    os.replace(tmp, cache)  # atomic: parallel runs never read a half-written file
    return df


def align_macro(raw: pd.DataFrame, sessions: pd.DatetimeIndex, lag_days: int = 1) -> pd.DataFrame:
    """Value at session t = latest observation dated on or before session t - lag.

    FRED stamps a value with its observation date, but it is published later (DGS10 the next
    business day). Shifting by `lag_days` sessions after forward-filling means a feature at t never
    uses an observation dated t or later.
    """
    union = raw.index.union(sessions)
    filled = raw.reindex(union).ffill().reindex(sessions)
    return filled.shift(lag_days)
