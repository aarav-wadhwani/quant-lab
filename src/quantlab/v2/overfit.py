"""Backtest-overfitting statistics: PBO via CSCV (Bailey, Borwein, Lopez de Prado, Zhu) and the
deflated Sharpe ratio (Bailey and Lopez de Prado)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, skew


def pbo_cscv(M: np.ndarray, S: int = 16) -> dict[str, float]:
    """M: T x N matrix of per-period returns for N trials. Returns PBO and the logit distribution."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T - T % S), S)
    def sr(X):
        return X.mean(0) / (X.std(0) + 1e-12)
    logits = []
    for c in combinations(range(S), S // 2):
        tr = np.concatenate([blocks[i] for i in c])
        te = np.concatenate([blocks[i] for i in range(S) if i not in c])
        best = int(np.argmax(sr(M[tr])))
        oos = sr(M[te])
        rank = (oos < oos[best]).sum() + 1
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "median_logit": float(np.median(logits)), "n_splits": len(logits)}


def deflated_sharpe(r: np.ndarray, trial_srs: np.ndarray) -> float:
    """Probability that the true per-period Sharpe exceeds the expected max of N null trials."""
    r = r[~np.isnan(r)]
    n = len(r)
    sr = r.mean() / r.std()
    N = len(trial_srs)
    g = 0.5772156649
    v = np.var(trial_srs, ddof=1) if N > 1 else 0.0
    sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    den = np.sqrt(1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2)
    return float(norm.cdf((sr - sr0) * np.sqrt(n - 1) / den))
