import numpy as np
import pandas as pd

from quantlab.v2.broker import plan_share_orders, target_shares
from quantlab.v2.live import replay

PX = pd.Series({"SPY": 500.0, "TLT": 90.0, "GLD": 200.0, "XLU": 70.0})


def test_target_shares_round_toward_zero():
    q = target_shares(pd.Series({"SPY": 1.0, "TLT": -0.1}), PX, 10_000)
    assert q["SPY"] == 20 and q["TLT"] == -11  # -11.1 truncates to -11, never -12


def test_flip_closes_first_then_opens_next_day():
    tgt = pd.Series({"SPY": 20, "TLT": -10})
    day1 = plan_share_orders(tgt, {"SPY": 20, "TLT": 15}, PX, 10_000, rebalance=True, min_trade_frac=0.0025)
    assert [(o.symbol, o.side, o.qty, o.leg) for o in day1] == [("TLT", "sell", 15, "close_leg")]
    day2 = plan_share_orders(tgt, {"SPY": 20, "TLT": 0}, PX, 10_000, rebalance=False, min_trade_frac=0.0025)
    assert [(o.symbol, o.side, o.qty, o.leg) for o in day2] == [("TLT", "sell", 10, "open_leg")]


def test_non_rebalance_day_ignores_drift_but_retries_missing_close():
    tgt = pd.Series({"SPY": 20, "GLD": 3})
    out = plan_share_orders(tgt, {"SPY": 19, "GLD": 3, "XLU": 5}, PX, 10_000, rebalance=False, min_trade_frac=0.0025)
    assert [(o.symbol, o.side, o.qty, o.leg) for o in out] == [("XLU", "sell", 5, "retry")]


def test_small_same_side_rebalance_trade_skipped():
    tgt = pd.Series({"SPY": 20, "TLT": 11})
    out = plan_share_orders(tgt, {"SPY": 20, "TLT": 10}, PX, 100_000, rebalance=True, min_trade_frac=0.0025)
    assert out == []  # 1 share of TLT = 0.09% of equity


def test_replay_costs_borrow_and_drift():
    idx = pd.bdate_range("2026-01-05", periods=3)
    hr = pd.DataFrame({"SPY": [0.01, 0.0, np.nan], "TLT": [-0.02, 0.0, np.nan]}, idx)
    tw = pd.DataFrame({"SPY": [1.1], "TLT": [-0.1]}, index=idx[:1])
    out, w = replay(tw, hr, np.array([0.001, 0.001]), borrow_bps=252.0)
    # day 1: gross 1.1*1% + 0.1*2% = 1.3%; borrow 0.1 * 1bp; entry cost (1.1 + 0.1) * 10bp
    assert np.isclose(out["strategy_return"].iloc[0], 0.013 - 0.1 * 1e-4 - 1.2 * 1e-3)
    assert len(out) == 2  # the last day's return is not known yet
    assert np.isclose(w.sum(), 1.0)


def test_stop_rules():
    from quantlab.v2.live import stop_check

    spy = pd.Series([0.01] * 20)
    assert not stop_check(spy, spy)["stop"]
    assert stop_check(spy - 0.006, spy)["stop"]  # trails by more than 10 points
