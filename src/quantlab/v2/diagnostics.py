"""Per-signal diagnostics: rank IC by horizon, t-stat, persistence, and cross-signal correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_ic(sig: pd.DataFrame, lab: pd.DataFrame) -> pd.Series:
    """Daily Spearman correlation across tickers."""
    a = sig.rank(axis=1)
    b = lab.where(sig.notna()).rank(axis=1)
    a = a.where(b.notna())
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    n = sig.notna().sum(axis=1)
    return (num / den).where(n >= 10)


def ic_stats(ic: pd.Series, step: int) -> tuple[float, float]:
    """Mean IC and a t-stat from non-overlapping observations (every `step` days)."""
    x = ic.dropna().iloc[::step]
    return float(ic.mean()), float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 else np.nan


def persistence(sig: pd.DataFrame, lag: int = 5) -> float:
    """Average cross-sectional rank correlation of the signal with itself `lag` days earlier."""
    return float(rank_ic(sig, sig.shift(lag)).mean())


def signal_correlation(sigs: dict[str, pd.DataFrame], every: int = 5) -> pd.DataFrame:
    names = list(sigs)
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = float(rank_ic(sigs[a].iloc[::every], sigs[b].iloc[::every]).mean())
            out.loc[a, b] = out.loc[b, a] = v
    return out
