"""Inputs for the research v2 pipeline: broad universe prices, yield curve, short rates, dividends."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quantlab.config import ROOT, load_config, universe
from quantlab.data.calendar import last_completed_session
from quantlab.data.macro import fetch_series
from quantlab.data.prices import Panel, load_prices

# Approximate effective durations (years) and credit-spread multipliers on Moody's Baa-10y spread.
# Documented approximations: ETF-level yield data is not free, so carry is built from the curve.
BOND_DURATION = {"SHY": 1.9, "IEF": 7.3, "TLT": 16.5, "AGG": 6.0, "LQD": 8.4, "TIP": 6.8, "HYG": 3.8}
CREDIT_MULT = {"LQD": 0.8, "HYG": 2.5}
CURVE = {"DGS3MO": 0.25, "DGS1": 1, "DGS2": 2, "DGS5": 5, "DGS7": 7, "DGS10": 10, "DGS20": 20, "DGS30": 30}


def load_v2_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config" / "research_v2.yaml") as f:
        v2 = yaml.safe_load(f)
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(v2["data"])
    for cls, add in v2["classes_add"].items():
        cfg.setdefault("classes_add", {})[cls] = add
    cfg["costs"]["half_spread_bps"].update(v2["costs_add_half_spread_bps"])
    cfg["protocol"] = v2["protocol"]
    cfg["universe_broad_add"] = v2["universe_broad_add"]
    return cfg


def universes(cfg: dict) -> dict[str, list[str]]:
    base = universe(cfg)
    return {"base": base, "broad": list(dict.fromkeys(base + cfg["universe_broad_add"]))}


def asset_classes(cfg: dict) -> dict[str, str]:
    from quantlab.config import asset_class

    out = asset_class(cfg)
    for cls, ts in cfg["classes_add"].items():
        for t in ts:
            out[t] = cls
    return out


@dataclass
class V2Inputs:
    panel: Panel
    curve: pd.DataFrame        # yields in decimals, columns = maturities in years, lagged 1 session
    baa_spread: pd.Series      # Moody's Baa minus 10y, decimals, lagged
    fx_rates: pd.DataFrame     # EUR, JPY 3m rates, decimals, lagged for publication
    div_yield: pd.DataFrame    # trailing 12m dividend / unadjusted close


def _align(s: pd.Series, sessions: pd.DatetimeIndex, lag_days: int = 1) -> pd.Series:
    union = s.index.union(sessions)
    return s.reindex(union).ffill().reindex(sessions).shift(lag_days)


def _dividend_yield(tickers: list[str], sessions: pd.DatetimeIndex, cache_dir: Path, refresh: bool) -> pd.DataFrame:
    path = cache_dir / "dividends.parquet"
    raw_path = cache_dir / "raw_close.parquet"
    if refresh or not path.exists() or not raw_path.exists():
        import yfinance as yf

        divs = {}
        for t in tickers:
            d = yf.Ticker(t).dividends
            if len(d):
                d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
                divs[t] = d
        pd.DataFrame(divs).to_parquet(path)
        raw = yf.download(tickers, start="2004-01-01", auto_adjust=False, progress=False)["Close"]
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
        raw.to_parquet(raw_path)
    divs = pd.read_parquet(path)
    raw = pd.read_parquet(raw_path).reindex(sessions)
    out = pd.DataFrame(index=sessions, columns=tickers, dtype=float)
    for t in tickers:
        if t not in divs or t not in raw:
            continue
        d = divs[t].dropna()
        d = d[d > 0]
        if d.empty:
            continue
        cum = d.cumsum()
        c = cum.reindex(cum.index.union(sessions)).ffill().fillna(0.0)
        trailing = c.reindex(sessions) - c.reindex(sessions - pd.Timedelta(days=365), method="ffill").fillna(0.0).to_numpy()
        out[t] = trailing.to_numpy() / raw[t].to_numpy()
    return out


def load_v2_inputs(cfg: dict, tickers: list[str], refresh: bool = True) -> V2Inputs:
    cache = Path(ROOT / cfg["data"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    end = last_completed_session()
    panel = load_prices(tickers, cfg["data"]["start"], cache, end=end, refresh=refresh)
    sessions = panel.index
    fred_path = cache / "fred_v2.parquet"
    if refresh or not fred_path.exists():
        pd.concat([fetch_series(s) for s in cfg["data"]["fred_extra"]], axis=1).to_parquet(fred_path)
    fred = pd.read_parquet(fred_path)
    curve = pd.DataFrame({m: _align(fred[s] / 100, sessions) for s, m in CURVE.items()})
    baa = _align(fred["BAA10Y"] / 100, sessions)
    fx = {}
    for name, sid in [("EUR", "IR3TIB01EZM156N"), ("JPY", "IR3TIB01JPM156N")]:
        s = fred[sid].dropna() / 100
        s.index = s.index + pd.DateOffset(days=45)  # monthly OECD series: assume usable ~45 days after the month starts
        fx[name] = _align(s, sessions)
    div = _dividend_yield(tickers, sessions, cache, refresh)
    return V2Inputs(panel, curve, baa, pd.DataFrame(fx), div)


def effective_breadth(returns: pd.DataFrame) -> float:
    """Effective number of independent bets: (sum of eigenvalues)^2 / sum of squared eigenvalues."""
    c = returns.dropna(axis=1, thresh=int(0.9 * len(returns))).dropna().corr().to_numpy()
    ev = np.linalg.eigvalsh(c)
    return float(ev.sum() ** 2 / (ev**2).sum())
