"""Signal families, modeled on the Macquarie Copper Scorecard design.

Each family is a function (panel, macro, ctx) -> dict[name, wide DataFrame]. Families are fit as
separate small models and then combined with weights that track their recent out-of-sample skill.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quantlab.data.prices import Panel
from quantlab.features.base import broadcast, log_ret, realized_vol, ts_z

Frames = dict[str, pd.DataFrame]


def momentum(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    c = panel.close
    m20 = log_ret(c, 20)
    return {
        "mom_5": log_ret(c, 5),
        "mom_20": m20,
        "mom_60": log_ret(c, 60),
        "mom_12_1": np.log(c.shift(21) / c.shift(252)),
        "ma50_gap": c / c.rolling(50, min_periods=40).mean() - 1,
        "rel_bench_20": m20.sub(m20[ctx["bench"]], axis=0),
        "xs_rank_20": m20.rank(axis=1, pct=True) - 0.5,
    }


def volatility(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    c, h, lo = panel.close, panel.high, panel.low
    v20, v60 = ctx["vol20"], realized_vol(c, 60)
    r = log_ret(c)
    down = np.sqrt((r.where(r < 0, 0.0) ** 2).rolling(20, min_periods=16).mean())
    park = np.sqrt((np.log(h / lo) ** 2).rolling(20, min_periods=16).mean() / (4 * np.log(2)))
    return {
        "vol_20": v20,
        "vol_ratio": v20 / v60 - 1,
        "downside_vol_20": down,
        "parkinson_20": park,
        "vol_chg_20": v20 / v20.shift(20) - 1,
    }


def volume(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    lv = np.log(panel.volume.where(panel.volume > 0))
    prev = lv.shift(1)
    z = (lv - prev.rolling(60, min_periods=48).mean()) / prev.rolling(60, min_periods=48).std()
    gap = np.log(panel.open / panel.close.shift(1))
    intraday = np.log(panel.close / panel.open)
    return {
        "volume_z": z,
        "volume_trend": lv.rolling(5, min_periods=4).mean() - lv.rolling(60, min_periods=48).mean(),
        "gap_5": gap.rolling(5, min_periods=4).mean(),
        "intraday_5": intraday.rolling(5, min_periods=4).mean(),
    }


def cross_asset(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    m20 = log_ret(panel.close, 20)
    classes = pd.Series(ctx["asset_class"]).reindex(m20.columns)
    class_mean = m20.T.groupby(classes).transform("mean").T
    tlt = m20["TLT"] if "TLT" in m20 else broadcast(pd.Series(0.0, index=m20.index), m20).iloc[:, 0]
    return {
        "beta_60": ctx["beta60"],
        "corr_60": ctx["corr60"],
        "rel_class_20": m20 - class_mean,
        "rel_bonds_20": m20.sub(tlt, axis=0),
    }


def credit_widening(panel: Panel) -> pd.Series:
    """Price-based credit spread proxy: 20d underperformance of HYG versus IEF (positive = widening).

    FRED's ICE BofA spread series only carries about three years of history, so the ETF ratio
    stands in for it over the full backtest.
    """
    ratio = np.log(panel.close["HYG"] / panel.close["IEF"])
    return -ratio.diff(20)


def _interact(series: pd.Series, like: pd.DataFrame, weight: pd.DataFrame) -> pd.DataFrame:
    return broadcast(series, like) * weight


def macro_family(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    """Lagged FRED indicators as exogenous drivers (the livestock SARIMAX idea), scaled by exposure."""
    like, beta, bond = panel.close, ctx["beta60"], ctx["is_bond"]
    dgs10_chg = macro["DGS10"].diff(20)
    hy_chg = credit_widening(panel)
    vix_z = ts_z(macro["VIXCLS"], 252)
    return {
        "rates_chg_x_beta": _interact(dgs10_chg, like, beta),
        "rates_chg_x_bond": _interact(dgs10_chg, like, bond),
        "credit_chg_x_beta": _interact(hy_chg, like, beta),
        "vix_z_x_beta": _interact(vix_z, like, beta),
    }


def curve(panel: Panel, macro: pd.DataFrame, ctx: dict) -> Frames:
    """Term-structure analogs: yield-curve slope and VIX versus its own trend."""
    like, beta, bond = panel.close, ctx["beta60"], ctx["is_bond"]
    slope_z = ts_z(macro["T10Y2Y"], 252)
    slope_chg = macro["T10Y2Y"].diff(20)
    vix_trend = macro["VIXCLS"] / macro["VIXCLS"].rolling(50, min_periods=40).mean() - 1
    return {
        "slope_z_x_beta": _interact(slope_z, like, beta),
        "slope_chg_x_bond": _interact(slope_chg, like, bond),
        "vix_trend_x_beta": _interact(vix_trend, like, beta),
    }


FAMILIES: dict[str, Callable[[Panel, pd.DataFrame, dict], Frames]] = {
    "momentum": momentum,
    "volatility": volatility,
    "volume": volume,
    "cross_asset": cross_asset,
    "macro": macro_family,
    "curve": curve,
}
