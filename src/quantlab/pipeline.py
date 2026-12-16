"""End-to-end steps shared by the backtest script and the daily live run."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantlab.config import sleeve_universe, universe
from quantlab.data.calendar import last_completed_session
from quantlab.data.macro import align_macro, load_macro_raw
from quantlab.data.prices import Panel, load_prices
from quantlab.features.registry import FeatureSet, build_features, labels
from quantlab.model.pricing import build_targets
from quantlab.model.walkforward import WalkForwardResult, run_walkforward


@dataclass
class Run:
    panel: Panel
    fs: FeatureSet
    wf: WalkForwardResult
    targets: pd.DataFrame
    pricing: pd.DataFrame


def load_inputs(cfg: dict, refresh: bool = True, end: pd.Timestamp | None = None) -> tuple[Panel, FeatureSet, pd.Series]:
    end = end or last_completed_session()
    d = cfg["data"]
    panel = load_prices(universe(cfg), d["start"], d["cache_dir"], end=end, refresh=refresh)
    macro = align_macro(load_macro_raw(d["fred_series"], d["cache_dir"], refresh=refresh), panel.index,
                        d["fred_publication_lag_days"])
    fs = build_features(panel, macro, cfg)
    y = labels(panel, fs.vol20, cfg["model"]["label_clip"], cfg["model"]["label_horizon"])
    return panel, fs, y


def rebuild_inputs(panel: Panel, cfg: dict) -> tuple[Panel, FeatureSet, pd.Series]:
    """Recompute features and labels for a panel that was patched in memory."""
    d = cfg["data"]
    macro = align_macro(load_macro_raw(d["fred_series"], d["cache_dir"], refresh=False), panel.index,
                        d["fred_publication_lag_days"])
    fs = build_features(panel, macro, cfg)
    y = labels(panel, fs.vol20, cfg["model"]["label_clip"], cfg["model"]["label_horizon"])
    return panel, fs, y


def run_model(panel: Panel, fs: FeatureSet, y: pd.Series, cfg: dict, start, end=None, verbose=False) -> Run:
    wf = run_walkforward(fs, y, cfg, start=str(pd.Timestamp(start).date()),
                         end=str(pd.Timestamp(end).date()) if end is not None else None, verbose=verbose)
    targets, pricing = build_targets(wf.combined, fs, cfg, sleeve_universe(cfg))
    return Run(panel, fs, wf, targets, pricing)
