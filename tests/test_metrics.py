import numpy as np
import pandas as pd

from quantlab.backtest import metrics as M


def test_drawdown_and_cagr():
    r = pd.Series([0.10, -0.50, 0.20])
    assert np.isclose(M.max_drawdown(r), -0.5)
    eq = 1.1 * 0.5 * 1.2
    assert np.isclose(M.cagr(pd.Series([0.001] * 252)), 1.001**252 - 1)
    assert np.isclose(M.equity(r).iloc[-1], eq)


def test_beta_and_ir():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0, 0.01, 2000))
    r = 1.5 * b + 0.0002
    beta, alpha = M.beta_alpha(r, b)
    assert np.isclose(beta, 1.5)
    assert np.isclose(alpha, 0.0002 * 252)
    assert np.isclose(M.tracking_error(b, b), 0.0)


def test_sharpe_scaling():
    r = pd.Series([0.01, -0.005] * 126)
    assert np.isclose(M.sharpe(r), r.mean() / r.std() * np.sqrt(252))


def test_factor_alpha_recovers_intercept():
    rng = np.random.default_rng(3)
    f = pd.DataFrame(rng.normal(0, 0.04, (240, 3)), columns=["a", "b", "c"])
    y = 0.004 + f @ np.array([1.0, 0.3, -0.2]) + rng.normal(0, 0.005, 240)
    out = M.factor_alpha(pd.Series(y), f)
    assert abs(out["alpha"] - 0.048) < 0.01
    assert out["t"] > 5
    assert out["r2"] > 0.9
