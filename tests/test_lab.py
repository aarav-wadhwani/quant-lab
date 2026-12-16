import json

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


def test_insights_build_from_committed_results():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "insights.py"
    spec = importlib.util.spec_from_file_location("insights", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = mod.build()
    assert len(data["insights"]) >= 10
    text = json.dumps(data)
    assert "—" not in text  # house style: no em dashes
    for x in data["insights"]:
        assert x["period"] and x["source"] and x["claim"]
