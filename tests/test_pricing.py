import numpy as np
import pandas as pd

from quantlab.model.pricing import capped_inverse_vol, price_and_size, trade_cost


def test_capped_inverse_vol_respects_cap_and_budget():
    vol = pd.Series({"A": 0.005, "B": 0.01, "C": 0.02, "D": 0.02})
    w = capped_inverse_vol(vol, 0.35, 0.10)
    assert (w <= 0.10 + 1e-12).all()
    assert np.isclose(w.sum(), 0.35)
    w2 = capped_inverse_vol(vol[["A", "B"]], 0.35, 0.10)
    assert np.isclose(w2.sum(), 0.20)  # only two names: the rest stays unallocated


def test_overlap_with_core_raises_hurdle(cfg):
    names = ["XLK", "GLD"]
    pred = pd.Series({"XLK": 0.05, "GLD": 0.05})
    vol = pd.Series({"XLK": 0.01, "GLD": 0.01})
    corr = pd.Series({"XLK": 0.9, "GLD": 0.0})
    cost = trade_cost(cfg, names)
    w, table = price_and_size(pred, vol, corr, 1, cost, cfg, names)
    assert table.loc["XLK", "hurdle"] > table.loc["GLD", "hurdle"]
    assert table.loc["GLD", "score"] > table.loc["XLK", "score"]


def test_no_edge_sends_sleeve_to_core(cfg):
    names = ["XLK", "GLD"]
    pred = pd.Series({"XLK": -0.1, "GLD": -0.1})
    vol = pd.Series({"XLK": 0.01, "GLD": 0.01})
    w, _ = price_and_size(pred, vol, pd.Series(0.0, index=names), 1, trade_cost(cfg, names), cfg, names)
    assert np.isclose(w["SPY"], 1.0)
    assert np.isclose(w.sum(), 1.0)
