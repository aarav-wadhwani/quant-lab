"""Daily portfolio simulator.

Timing matches the live loop exactly: targets are decided at the close of t, orders fill at the
open of t+1, and the position earns open[t+1] -> open[t+2]. Weights drift with returns between
rebalances; a position only trades when its target moved more than the dead-band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series        # net daily return, indexed by decision date
    gross: pd.Series
    costs: pd.Series
    turnover: pd.Series       # one-way traded weight per day
    weights: pd.DataFrame     # post-trade weights held over each period
    traded: pd.DataFrame | None = None  # absolute weight traded per asset per day


def simulate(
    targets: pd.DataFrame,
    hold_ret: pd.DataFrame,
    cost_per_unit: pd.Series,
    deadband: float = 0.0,
) -> BacktestResult:
    tickers = list(targets.columns)
    R = hold_ret.reindex(index=targets.index, columns=tickers)
    valid = R.notna().any(axis=1)          # last two sessions have no realized hold return yet
    T, R = targets[valid], R[valid].fillna(0.0)
    c = cost_per_unit.reindex(tickers).fillna(0.0).to_numpy()

    n, m = T.shape
    w = np.zeros(m)
    out_ret, out_gross, out_cost, out_turn = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    held = np.zeros((n, m))
    trades = np.zeros((n, m))
    Tv, Rv = T.to_numpy(), R.to_numpy()
    for k in range(n):
        tgt = Tv[k]
        diff = tgt - w
        trade = (np.abs(diff) > deadband) | ((tgt == 0) & (w != 0)) | (k == 0)
        new_w = np.where(trade, tgt, w)
        traded = np.abs(new_w - w)
        cost = float(traded @ c)
        gross = float(new_w @ Rv[k])
        net = gross - cost
        out_ret[k], out_gross[k], out_cost[k], out_turn[k] = net, gross, cost, traded.sum() / 2
        held[k] = new_w
        trades[k] = traded
        growth = 1 + gross
        w = new_w * (1 + Rv[k]) / growth if growth > 0 else new_w
    idx = T.index
    return BacktestResult(
        returns=pd.Series(out_ret, idx, name="net"),
        gross=pd.Series(out_gross, idx, name="gross"),
        costs=pd.Series(out_cost, idx, name="costs"),
        turnover=pd.Series(out_turn, idx, name="turnover"),
        weights=pd.DataFrame(held, idx, tickers),
        traded=pd.DataFrame(trades, idx, tickers),
    )
