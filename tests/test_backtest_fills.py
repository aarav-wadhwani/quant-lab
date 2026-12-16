"""The simulator must earn open-to-open returns starting the session after the decision."""

import numpy as np
import pandas as pd

from quantlab.backtest.engine import simulate
from quantlab.data.prices import Panel
from quantlab.features.registry import hold_returns


def _panel():
    idx = pd.bdate_range("2024-01-01", periods=6)
    # closes rise 10% a day; opens are flat except one jump. Close-to-close would show big gains.
    close = pd.DataFrame({"A": [100, 110, 121, 133.1, 146.41, 161.05]}, idx)
    open_ = pd.DataFrame({"A": [100, 100, 100, 150, 150, 150]}, idx, dtype=float)
    frames = {"open": open_, "high": close * 1.01, "low": open_ * 0.99, "close": close.astype(float),
              "volume": close * 0 + 1e6}
    return Panel(**frames)


def test_open_to_open_not_close_to_close():
    p = _panel()
    hr = hold_returns(p)
    targets = pd.DataFrame({"A": 1.0}, index=p.index)
    res = simulate(targets, hr, pd.Series({"A": 0.0}))
    # decision day 0 earns open1 -> open2 = 0; day 1 earns open2 -> open3 = +50%
    assert np.isclose(res.returns.iloc[0], 0.0)
    assert np.isclose(res.returns.iloc[1], 0.5)
    assert np.isclose(res.returns.iloc[2], 0.0)
    assert len(res.returns) == 4  # last two sessions have no realized hold return


def test_costs_and_deadband():
    idx = pd.bdate_range("2024-01-01", periods=5)
    hr = pd.DataFrame({"A": 0.0, "B": 0.0}, idx)
    targets = pd.DataFrame({"A": [0.5, 0.51, 0.6, 0.6, 0.6], "B": [0.5, 0.49, 0.4, 0.4, 0.4]}, idx)
    res = simulate(targets, hr, pd.Series({"A": 0.001, "B": 0.001}), deadband=0.02)
    assert np.isclose(res.costs.iloc[0], 0.001)            # initial buy of 100%
    assert res.costs.iloc[1] == 0                          # 1% move is inside the band
    assert np.isclose(res.costs.iloc[2], 0.2 * 0.001)      # 10% + 10% traded
