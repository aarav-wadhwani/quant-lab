import numpy as np
import pandas as pd
import pytest

from quantlab.config import load_config
from quantlab.data.prices import Panel

TICKERS = ["SPY", "QQQ", "XLK", "XLE", "TLT", "IEF", "HYG", "GLD", "DBA"]


@pytest.fixture
def cfg():
    c = load_config()
    c["universe"].update(
        benchmark="SPY", core="SPY", equity_index=["QQQ"], sectors=["XLK", "XLE"],
        bonds=["TLT", "IEF", "HYG"], commodities=["GLD", "DBA"],
    )
    c["features"]["warmup_days"] = 260
    c["model"]["train_window"] = 120
    return c


@pytest.fixture
def panel():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2015-01-01", periods=700)
    n, m = len(idx), len(TICKERS)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (n, m)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.003, (n, m)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, (n, m)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, (n, m)))
    vol = rng.lognormal(14, 0.3, (n, m))
    frames = {k: pd.DataFrame(v, idx, TICKERS) for k, v in
              dict(open=open_, high=high, low=low, close=close, volume=vol).items()}
    # ragged history: DBA starts late, like a real ETF launched mid-sample
    for f in frames.values():
        f.loc[: idx[150], "DBA"] = np.nan
    return Panel(**frames)


@pytest.fixture
def macro(panel):
    rng = np.random.default_rng(11)
    idx = panel.index
    return pd.DataFrame({
        "DGS10": 2 + np.cumsum(rng.normal(0, 0.03, len(idx))),
        "T10Y2Y": 1 + np.cumsum(rng.normal(0, 0.02, len(idx))),
        "VIXCLS": 18 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))) * 0.2),
    }, index=idx)
