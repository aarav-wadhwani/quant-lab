"""A feature at date t must not change when every row after t is deleted."""

import numpy as np
import pandas as pd

from quantlab.data.macro import align_macro
from quantlab.features.registry import build_features, hold_returns, labels


def test_features_identical_on_truncated_history(panel, macro, cfg):
    full = build_features(panel, macro, cfg)
    for cut in [420, 500, 620]:
        t = panel.index[cut]
        part = build_features(panel.truncate(t), macro.loc[:t], cfg)
        a = full.X.xs(t, level="date").sort_index()
        b = part.X.xs(t, level="date").sort_index()
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-12)
        assert full.regime.loc[t] == part.regime.loc[t]
        assert np.allclose(full.vol20.loc[t].dropna(), part.vol20.loc[t].dropna())


def test_future_shock_does_not_move_past_features(panel, macro, cfg):
    t = panel.index[500]
    shocked = panel.truncate(panel.index[-1])
    for f in ["open", "high", "low", "close"]:
        frame = getattr(shocked, f)
        frame.loc[frame.index > t] *= 3.0
    a = build_features(panel, macro, cfg).X.loc[:t]
    b = build_features(shocked, macro, cfg).X.loc[:t]
    pd.testing.assert_frame_equal(a, b)


def test_fred_values_lag_publication():
    raw = pd.DataFrame({"DGS10": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    sessions = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    out = align_macro(raw, pd.DatetimeIndex(sessions), lag_days=1)["DGS10"]
    # the value stamped 2024-01-03 is first usable on 2024-01-04
    assert np.isnan(out.iloc[0])
    assert out.loc["2024-01-03"] == 1.0
    assert out.loc["2024-01-04"] == 2.0
    assert out.loc["2024-01-05"] == 3.0


def test_label_uses_only_future_opens(panel):
    hr = hold_returns(panel)
    o = panel.open
    t = 300
    assert np.isclose(hr.iloc[t, 0], o.iloc[t + 2, 0] / o.iloc[t + 1, 0] - 1)
    assert hr.iloc[-1].isna().all() and hr.iloc[-2].isna().all()


def test_walkforward_never_trains_on_unrealized_labels(panel, macro, cfg):
    """Poison every label that would not be known yet; predictions must not change."""
    from quantlab.model.walkforward import run_walkforward

    fs = build_features(panel, macro, cfg)
    y = labels(panel, fs.vol20, 5.0, cfg["model"]["label_horizon"])
    t = panel.index[560]
    cfg["model"]["family_reweight_every"] = 5
    base = run_walkforward(fs, y, cfg, start=str(panel.index[540].date()), end=str(t.date()))
    poisoned = y.copy()
    from quantlab.features.registry import label_gap

    known_end = panel.index[560 - label_gap(cfg["model"]["label_horizon"])]
    d = poisoned.index.get_level_values("date")
    poisoned[d > known_end] = 1e6
    alt = run_walkforward(fs, poisoned, cfg, start=str(panel.index[540].date()), end=str(t.date()))
    a = base.combined.xs(t, level="date")
    b = alt.combined.xs(t, level="date")
    pd.testing.assert_series_equal(a, b)


def test_signal_smoothing_is_causal():
    from quantlab.model.pricing import smooth_signal

    idx = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=30), ["A", "B"]], names=["date", "ticker"])
    s = pd.Series(np.random.default_rng(1).normal(size=len(idx)), idx)
    full = smooth_signal(s, 5)
    cut = s[s.index.get_level_values("date") <= idx[39][0]]
    part = smooth_signal(cut, 5)
    pd.testing.assert_frame_equal(full.loc[: idx[39][0]], part)
