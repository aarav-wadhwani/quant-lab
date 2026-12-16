"""Relative value step: price each ETF's expected return against the risk it brings.

Adapted, at the concept level only, from a risk-based relative value pricing framework built for
evaluating asset-based finance deals: a position must offer more expected return than the
compensation its risk requires, and risk that overlaps what the book already holds (the SPY core)
must be paid for. Sizing is inverse volatility inside a fixed risk budget.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def trade_cost(cfg: dict, tickers: list[str]) -> pd.Series:
    c = cfg["costs"]
    half = {t: c["half_spread_bps"].get(t, c["default_half_spread_bps"]) for t in tickers}
    return pd.Series({t: (c["slippage_bps"] + half[t]) / 1e4 for t in tickers})


def capped_inverse_vol(vol: pd.Series, budget: float, cap: float) -> pd.Series:
    """Inverse-vol weights summing to at most `budget`, no name above `cap`."""
    w = pd.Series(0.0, index=vol.index)
    free = list(vol.index)
    remaining = budget
    while free and remaining > 1e-12:
        inv = 1.0 / vol[free]
        trial = remaining * inv / inv.sum()
        over = trial[trial > cap]
        if over.empty:
            w[free] += trial
            break
        w[over.index] = cap
        remaining -= cap * len(over)
        free = [t for t in free if t not in over.index]
    return w


def price_and_size(
    pred: pd.Series,      # vol-scaled expected return per ticker for this date
    vol: pd.Series,       # daily vol forecast
    corr_core: pd.Series, # correlation to the core holding
    regime: int,
    cost: pd.Series,
    cfg: dict,
    sleeve: list[str],
    held: set[str] | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    p = cfg["portfolio"]
    core = cfg["universe"]["core"]
    names = [t for t in pred.index if t in sleeve and np.isfinite(vol.get(t, np.nan)) and vol[t] > 0]
    pred, vol = pred[names], vol[names]
    corr = corr_core.reindex(names).fillna(0.0)
    h = cfg["model"].get("label_horizon", 1)
    mu = pred * vol * np.sqrt(h) / h                                # expected return per session
    charge = p["risk_charge"] * (p["risk_off_multiplier"] if regime < 0 else 1.0)
    hurdle = 2 * cost.reindex(names) / p["hold_horizon_days"] + charge * vol * corr.clip(lower=0)
    edge = mu - hurdle
    score = edge / vol                                              # edge per unit of risk
    table = pd.DataFrame({"mu": mu, "hurdle": hurdle, "edge": edge, "score": score, "vol": vol})
    ranked = score[edge > 0].sort_values(ascending=False)
    picks = list(ranked.head(p["max_names"]).index)
    if held:
        # Hysteresis: a name already held stays while it still clears the hurdle and ranks inside the buffer.
        buffer = list(ranked.head(int(p["max_names"] * p.get("rank_buffer", 1.0))).index)
        keep = [t for t in buffer if t in held]
        fresh = [t for t in picks if t not in keep]
        picks = (keep + fresh)[: max(p["max_names"], len(keep))]
    sleeve_w = capped_inverse_vol(vol[picks], p["sleeve_weight"], p["max_weight"]) if len(picks) else pd.Series(dtype=float)
    weights = pd.Series(0.0, index=[core, *names])
    weights[sleeve_w.index] = sleeve_w
    leftover = p["sleeve_weight"] - sleeve_w.sum()
    weights[core] = p["core_weight"] + (leftover if p["unallocated_to"] == "core" else 0.0)
    table["weight"] = weights.reindex(table.index).fillna(0.0)
    return weights, table


def smooth_signal(combined: pd.Series, halflife: float) -> pd.DataFrame:
    """Date x ticker signal, EWMA-smoothed over past sessions only (no centered windows)."""
    wide = combined.unstack("ticker").sort_index()
    if halflife and halflife > 0:
        present = wide.notna()
        wide = wide.ewm(halflife=halflife, ignore_na=True).mean().where(present)
    return wide


def build_targets(wf_combined: pd.Series, fs, cfg: dict, sleeve: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Target weights for every decision date, plus the pricing table for each."""
    tickers = list(fs.eligible.columns)
    cost = trade_cost(cfg, tickers)
    rows, tables = {}, []
    held: set[str] = set()
    wide = smooth_signal(wf_combined, cfg["portfolio"].get("signal_halflife", 0))
    for t, pred in wide.iterrows():
        pred = pred.dropna()
        w, table = price_and_size(
            pred, fs.vol20.loc[t], fs.corr60.loc[t], int(fs.regime.loc[t]), cost, cfg, sleeve, held
        )
        held = {k for k, v in w.items() if v > 0 and k in sleeve}
        rows[t] = w.reindex(tickers).fillna(0.0)
        table["date"] = t
        tables.append(table)
    targets = pd.DataFrame(rows).T.sort_index()
    return targets, pd.concat(tables).reset_index(names="ticker")
