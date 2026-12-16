"""Formulaic alpha library (research v2). Every signal: higher = more bullish; signs fixed from the
literature (see docs/research/preregistration.md), nothing fitted. Values use data up to the close of t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.v2.data import BOND_DURATION, CREDIT_MULT, V2Inputs

CATEGORIES = {
    "momentum": ["tsmom_1m", "tsmom_3m", "tsmom_12m", "xsmom_12_1", "resid_mom_12_1", "trend_ma", "high_52w"],
    "reversal": ["resid_rev_5", "sscore_60"],
    "low_risk": ["low_vol", "bab", "lottery", "idio_vol"],
    "carry": ["carry"],
    "season_volume": ["seasonal", "volume_shock"],
    "value_skew": ["value_5y", "neg_skew"],
}
SIGNALS = [s for v in CATEGORIES.values() for s in v]
BENCH = "SPY"
MIN_HISTORY = 252


def zscore_xs(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Winsorize then z-score across tickers each day."""
    m, s = df.mean(axis=1), df.std(axis=1)
    z = df.sub(m, axis=0).div(s.replace(0, np.nan), axis=0).clip(-clip, clip)
    m2, s2 = z.mean(axis=1), z.std(axis=1)
    return z.sub(m2, axis=0).div(s2.replace(0, np.nan), axis=0)


def betas(ret: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    spy = ret[BENCH]
    return ret.rolling(window, min_periods=126).cov(spy).div(spy.rolling(window, min_periods=126).var(), axis=0)


def residual_returns(ret: pd.DataFrame, beta: pd.DataFrame) -> pd.DataFrame:
    """r_i - beta_i(t-1) * r_SPY, using yesterday's beta so the residual is known at t."""
    return ret - beta.shift(1).mul(ret[BENCH], axis=0)


def residual_label(inp: V2Inputs, beta: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Forward open[t+1] -> open[t+1+h] return minus beta_t x SPY's return over the same window."""
    o = inp.panel.open
    fwd = o.shift(-(1 + horizon)) / o.shift(-1) - 1
    return fwd - beta.mul(fwd[BENCH], axis=0)


def _carry(inp: V2Inputs, classes: dict[str, str], tickers: list[str]) -> pd.DataFrame:
    idx = inp.panel.index
    curve = inp.curve
    mats = np.array(curve.columns, dtype=float)
    out = pd.DataFrame(index=idx, columns=tickers, dtype=float)
    y3m = curve[0.25]

    def y_at(d):  # linear interpolation on the curve at maturity d, row-wise
        j = np.searchsorted(mats, d)
        lo, hi = mats[max(j - 1, 0)], mats[min(j, len(mats) - 1)]
        if hi == lo:
            return curve[lo]
        return curve[lo] + (curve[hi] - curve[lo]) * (d - lo) / (hi - lo)

    for t in tickers:
        cls = classes.get(t)
        if t in BOND_DURATION:
            d = BOND_DURATION[t]
            y, y_roll = y_at(d), y_at(max(d - 1, 0.25))
            c = y - y3m + d * (y - y_roll)  # yield over funding plus one year of roll-down
            if t in CREDIT_MULT:
                c = c + CREDIT_MULT[t] * inp.baa_spread
            out[t] = c
        elif t == "UUP":
            out[t] = y3m - inp.fx_rates["EUR"]
        elif t == "FXE":
            out[t] = inp.fx_rates["EUR"] - y3m
        elif t == "FXY":
            out[t] = inp.fx_rates["JPY"] - y3m
        elif cls == "equity" or t in ("XLRE", "IYR"):
            out[t] = inp.div_yield.get(t)
    # z-score within asset class (needs at least 3 members), so units never mix across classes
    res = pd.DataFrame(index=idx, columns=tickers, dtype=float)
    for cls in set(classes.get(t) for t in tickers):
        cols = [t for t in tickers if classes.get(t) == cls and out[t].notna().any()]
        if t == "UUP":
            pass
        if len(cols) >= 3:
            res[cols] = zscore_xs(out[cols])
    return res


def build_signals(inp: V2Inputs, tickers: list[str], classes: dict[str, str]) -> dict[str, pd.DataFrame]:
    c = inp.panel.close[tickers]
    v = inp.panel.volume[tickers]
    r = np.log(c).diff()
    beta = betas(r)
    res = residual_returns(r, beta)
    vol63 = r.rolling(63).std()
    vol252 = r.rolling(252).std()
    rv63 = res.rolling(63).std()
    raw: dict[str, pd.DataFrame] = {}
    raw["tsmom_1m"] = r.rolling(21).sum() / (vol63 * np.sqrt(21))
    raw["tsmom_3m"] = r.rolling(63).sum() / (vol63 * np.sqrt(63))
    raw["tsmom_12m"] = r.rolling(252).sum() / (vol252 * np.sqrt(252))
    raw["xsmom_12_1"] = np.log(c.shift(21) / c.shift(252))
    raw["resid_mom_12_1"] = res.shift(21).rolling(231).sum() / (res.rolling(252).std() * np.sqrt(231))
    raw["trend_ma"] = c.rolling(50).mean() / c.rolling(200).mean() - 1
    raw["high_52w"] = c / c.rolling(252).max()
    raw["resid_rev_5"] = -res.rolling(5).sum() / (rv63 * np.sqrt(5))
    cum = res.rolling(60).sum()
    raw["sscore_60"] = -(res.rolling(60).apply(lambda x: (np.cumsum(x)[-1] - np.cumsum(x).mean()) / (np.cumsum(x).std() + 1e-12), raw=True))
    del cum
    raw["low_vol"] = -vol63
    raw["bab"] = -beta
    raw["lottery"] = -r.rolling(21).max()
    raw["idio_vol"] = -rv63
    raw["carry"] = _carry(inp, classes, tickers)
    # seasonality: mean return of the same calendar month over the previous 1 to 10 years
    mret = c.resample("ME").last().pct_change()
    seas = pd.DataFrame(index=mret.index, columns=tickers, dtype=float)
    lagged = [mret.shift(12 * k) for k in range(1, 11)]
    stack = np.stack([lg.to_numpy() for lg in lagged])
    cnt = np.sum(~np.isnan(stack), axis=0)
    seas[:] = np.where(cnt >= 3, np.nanmean(np.where(np.isnan(stack), np.nan, stack), axis=0), np.nan)
    # value of month M is known from month M's start (it uses only prior years)
    seas.index = seas.index.to_period("M")
    raw["seasonal"] = pd.DataFrame(seas.reindex(c.index.to_period("M")).to_numpy(), index=c.index, columns=tickers)
    lv = np.log(v.replace(0, np.nan))
    raw["volume_shock"] = lv.rolling(21).mean() - lv.rolling(252).mean()
    raw["value_5y"] = -np.log(c.shift(252) / c.shift(1260))
    raw["neg_skew"] = -r.rolling(63).skew()
    # eligibility: enough history; the benchmark is scored 0 by construction
    elig = c.notna().rolling(MIN_HISTORY).sum() >= MIN_HISTORY
    elig[BENCH] = False
    out = {}
    for k in SIGNALS:
        x = raw[k].where(elig)
        out[k] = zscore_xs(x.replace([np.inf, -np.inf], np.nan))
    out["_beta"] = beta
    out["_resid_vol"] = rv63
    out["_elig"] = elig
    return out
