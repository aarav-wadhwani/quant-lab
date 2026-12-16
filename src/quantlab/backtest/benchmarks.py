"""Benchmarks the strategy has to beat. The naive sleeve is the one that tests the model."""

from __future__ import annotations

import pandas as pd

from quantlab.model.pricing import capped_inverse_vol


def buy_and_hold(index: pd.DatetimeIndex, tickers: list[str], ticker: str) -> pd.DataFrame:
    t = pd.DataFrame(0.0, index=index, columns=tickers)
    t[ticker] = 1.0
    return t


def sixty_forty(index: pd.DatetimeIndex, tickers: list[str], eq: str = "SPY", bond: str = "IEF") -> pd.DataFrame:
    t = pd.DataFrame(0.0, index=index, columns=tickers)
    t[eq], t[bond] = 0.6, 0.4
    return t


def naive_sleeve(index: pd.DatetimeIndex, tickers: list[str], fs, cfg: dict, sleeve: list[str]) -> pd.DataFrame:
    """Same SPY core, sleeve spread inverse-vol across every eligible ETF. No model at all."""
    p = cfg["portfolio"]
    core = cfg["universe"]["core"]
    rows = {}
    for d in index:
        elig = fs.eligible.loc[d]
        vol = fs.vol20.loc[d, [t for t in sleeve if elig.get(t, False)]].dropna()
        vol = vol[vol > 0]
        w = capped_inverse_vol(vol, p["sleeve_weight"], p["max_weight"])
        row = pd.Series(0.0, index=tickers)
        row[w.index] = w
        row[core] = p["core_weight"] + (p["sleeve_weight"] - w.sum())
        rows[d] = row
    return pd.DataFrame(rows).T
