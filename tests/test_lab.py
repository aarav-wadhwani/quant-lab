import numpy as np
import pandas as pd

from quantlab.lab.build import sleeve_only, trade_stats


def test_trade_stats_counts_holding_spells():
    idx = pd.bdate_range("2020-01-01", periods=6)
    w = pd.DataFrame({"SPY": 0.0, "GLD": [0.1, 0.1, 0, 0.1, 0, 0]}, idx)
    hr = pd.DataFrame({"SPY": 0.01, "GLD": [0.02, 0.02, 0.0, -0.01, 0.0, 0.0]}, idx)
    out = trade_stats(w, hr, ["GLD"], {"all": (idx[0], idx[-1])})["all"]
    assert out["trades"] == 2
    assert np.isclose(out["win_rate"], 0.5)          # +4.04% spell wins, -1% spell loses
    assert np.isclose(out["beat_spy_rate"], 0.5)
    assert np.isclose(out["avg_hold_days"], 1.5)


def test_sleeve_only_rescales_and_parks_rest_in_core(cfg):
    idx = pd.bdate_range("2020-01-01", periods=2)
    t = pd.DataFrame({"SPY": [0.65, 1.0], "GLD": [0.35, 0.0]}, idx)
    so = sleeve_only(t, cfg, ["GLD"])
    assert np.allclose(so["GLD"], [1.0, 0.0])
    assert np.allclose(so["SPY"], [0.0, 1.0])
