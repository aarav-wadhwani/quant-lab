"""Monthly factor returns for multi-factor alpha.

Equity factors (Mkt-RF, SMB, HML, momentum, RF) come from the Kenneth R. French Data Library.
Two cross-asset factors are built from ETF prices because the sleeve also holds bonds and
commodities: TERM = IEF minus the T-bill, CMDTY = DBC minus the T-bill.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
FILES = {"ff3": "F-F_Research_Data_Factors_daily", "mom": "F-F_Momentum_Factor_daily"}
FACTORS = ["mkt", "smb", "hml", "mom", "term", "cmdty"]


def _french_daily(name: str, cache_dir: Path, refresh: bool) -> pd.DataFrame:
    path = cache_dir / f"{name}.csv"
    if refresh or not path.exists():
        r = requests.get(FRENCH.format(name=name), timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            path.write_bytes(z.read(z.namelist()[0]))
    lines = path.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    rows = [ln for ln in lines[start:] if ln[:1].isdigit() or ln.startswith(",")]
    df = pd.read_csv(io.StringIO("\n".join(rows)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float).replace([-99.99, -999.0], float("nan")) / 100


def monthly_factors(close: pd.DataFrame, cache_dir: str | Path, refresh: bool = True) -> pd.DataFrame:
    """Calendar-month factor returns, indexed by 'YYYY-MM'."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ff = _french_daily(FILES["ff3"], cache_dir, refresh).join(_french_daily(FILES["mom"], cache_dir, refresh), how="inner")
    key = ff.index.strftime("%Y-%m")
    m = (1 + ff).groupby(key).prod() - 1
    m = m.rename(columns={"Mkt-RF": "mkt", "SMB": "smb", "HML": "hml", "Mom": "mom", "RF": "rf"})
    px = close[["IEF", "DBC"]].groupby(close.index.strftime("%Y-%m")).last().pct_change()
    m["term"] = px["IEF"].reindex(m.index) - m["rf"]
    m["cmdty"] = px["DBC"].reindex(m.index) - m["rf"]
    return m[[*FACTORS, "rf"]]
