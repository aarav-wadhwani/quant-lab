"""Builds the full feature panel, the label, and the risk inputs the portfolio step needs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.data.prices import Panel
from quantlab.features.base import eligible_mask, realized_vol, rolling_beta_corr
from quantlab.features.families import FAMILIES, credit_widening


@dataclass
class FeatureSet:
    X: pd.DataFrame                 # index (date, ticker), one column per feature
    families: dict[str, list[str]]  # family -> feature columns
    eligible: pd.DataFrame          # wide bool: asset tradable on date
    vol20: pd.DataFrame             # wide daily vol (risk forecast)
    corr60: pd.DataFrame            # wide 60d correlation to the core
    regime: pd.Series               # +1 risk-on, -1 risk-off


def _context(panel: Panel, cfg: dict) -> dict:
    from quantlab.config import asset_class

    bench = cfg["universe"]["benchmark"]
    beta, corr = rolling_beta_corr(panel.close, bench, 60)
    classes = asset_class(cfg)
    is_bond = pd.DataFrame(
        {t: np.full(len(panel.index), 1.0 if classes.get(t) == "bond" else 0.0) for t in panel.tickers},
        index=panel.index,
    )
    return {
        "bench": bench,
        "vol20": realized_vol(panel.close, 20),
        "beta60": beta,
        "corr60": corr,
        "is_bond": is_bond,
        "asset_class": classes,
    }


def regime_series(panel: Panel, macro: pd.DataFrame, bench: str) -> pd.Series:
    """Risk-off when two of three fire: benchmark below 200d average, VIX z > 1, credit widening."""
    c = panel.close[bench]
    below = c < c.rolling(200, min_periods=160).mean()
    vix = macro["VIXCLS"]
    vix_hot = (vix - vix.rolling(252, min_periods=200).mean()) / vix.rolling(252, min_periods=200).std() > 1
    hy = credit_widening(panel)
    hy_wide = hy > hy.rolling(252, min_periods=200).std()
    score = below.astype(int) + vix_hot.astype(int) + hy_wide.astype(int)
    return pd.Series(np.where(score >= 2, -1, 1), index=panel.index, name="regime")


def build_features(panel: Panel, macro: pd.DataFrame, cfg: dict) -> FeatureSet:
    macro = macro.reindex(panel.index)
    ctx = _context(panel, cfg)
    elig = eligible_mask(panel, cfg["features"]["warmup_days"])
    cols, families = {}, {}
    for fam, fn in FAMILIES.items():
        frames = fn(panel, macro, ctx)
        families[fam] = list(frames)
        for name, frame in frames.items():
            cols[name] = frame.replace([np.inf, -np.inf], np.nan).where(elig)
    X = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
    X.index.names = ["date", "ticker"]
    keep = elig.stack(future_stack=True)
    X = X[keep.reindex(X.index).fillna(False).to_numpy()]
    return FeatureSet(
        X=X,
        families=families,
        eligible=elig,
        vol20=ctx["vol20"],
        corr60=ctx["corr60"],
        regime=regime_series(panel, macro, ctx["bench"]),
    )


def hold_returns(panel: Panel) -> pd.DataFrame:
    """Return earned by a weight decided at the close of t: open[t+2] / open[t+1] - 1.

    Orders are computed after the close of t and fill at the next open, so this open-to-open
    window is the only one the strategy can actually capture.
    """
    o = panel.open
    return o.shift(-2) / o.shift(-1) - 1


def forward_returns(panel: Panel, horizon: int) -> pd.DataFrame:
    """open[t+1+h] / open[t+1] - 1: what a position entered at the next open earns over h sessions."""
    o = panel.open
    return o.shift(-(1 + horizon)) / o.shift(-1) - 1


def label_gap(horizon: int) -> int:
    """Sessions between the newest usable label date and the decision date."""
    return horizon + 1


def labels(panel: Panel, vol20: pd.DataFrame, clip: float, horizon: int = 1) -> pd.Series:
    y = (forward_returns(panel, horizon) / (vol20 * np.sqrt(horizon))).clip(-clip, clip)
    s = y.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s.rename("y")
