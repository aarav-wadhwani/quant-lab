"""Shared building blocks. Every function here uses data at or before row t only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.data.prices import Panel


def log_ret(close: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return np.log(close / close.shift(n))


def realized_vol(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return log_ret(close).rolling(n, min_periods=int(n * 0.8)).std()


def rolling_beta_corr(close: pd.DataFrame, bench: str, n: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = log_ret(close)
    rb = r[bench]
    cov = r.rolling(n, min_periods=int(n * 0.8)).cov(rb)
    var_b = rb.rolling(n, min_periods=int(n * 0.8)).var()
    beta = cov.div(var_b, axis=0)
    corr = r.rolling(n, min_periods=int(n * 0.8)).corr(rb)
    return beta, corr


def ts_z(s: pd.Series | pd.DataFrame, n: int) -> pd.Series | pd.DataFrame:
    m = s.rolling(n, min_periods=int(n * 0.8)).mean()
    sd = s.rolling(n, min_periods=int(n * 0.8)).std()
    return (s - m) / sd


def broadcast(s: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    """Repeat a date-indexed series across all tickers."""
    return pd.DataFrame(np.repeat(s.to_numpy()[:, None], like.shape[1], axis=1), index=like.index, columns=like.columns)


def eligible_mask(panel: Panel, warmup: int) -> pd.DataFrame:
    """True once an asset has `warmup` sessions of history (handles ragged inception dates)."""
    has = panel.close.notna()
    return has.cumsum() > warmup
