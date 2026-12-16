"""Performance statistics. Daily returns, 252 sessions a year, zero risk-free rate."""

from __future__ import annotations

import numpy as np
import pandas as pd

A = 252


def equity(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def max_drawdown(r: pd.Series) -> float:
    e = equity(r)
    return float((e / e.cummax() - 1).min())


def cagr(r: pd.Series) -> float:
    years = len(r) / A
    return float(equity(r).iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan


def sharpe(r: pd.Series) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(A)) if sd > 0 else np.nan


def sortino(r: pd.Series) -> float:
    dd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    return float(r.mean() / dd * np.sqrt(A)) if dd > 0 else np.nan


def beta_alpha(r: pd.Series, b: pd.Series) -> tuple[float, float]:
    df = pd.concat([r, b], axis=1).dropna()
    var = df.iloc[:, 1].var()
    beta = df.iloc[:, 0].cov(df.iloc[:, 1]) / var if var > 0 else np.nan
    alpha = (df.iloc[:, 0].mean() - beta * df.iloc[:, 1].mean()) * A
    return float(beta), float(alpha)


def tracking_error(r: pd.Series, b: pd.Series) -> float:
    return float((r - b).std() * np.sqrt(A))


def information_ratio(r: pd.Series, b: pd.Series) -> float:
    a = r - b
    return float(a.mean() / a.std() * np.sqrt(A)) if a.std() > 0 else np.nan


def summary(r: pd.Series, bench: pd.Series, turnover: pd.Series | None = None,
            costs: pd.Series | None = None) -> dict[str, float]:
    r, bench = r.dropna(), bench.reindex(r.index).fillna(0.0)
    beta, alpha = beta_alpha(r, bench)
    out = {
        "Total return": float(equity(r).iloc[-1] - 1),
        "CAGR": cagr(r),
        "Volatility": float(r.std() * np.sqrt(A)),
        "Sharpe": sharpe(r),
        "Sortino": sortino(r),
        "Max drawdown": max_drawdown(r),
        "Beta vs SPY": beta,
        "Alpha vs SPY": alpha,
        "Tracking error": tracking_error(r, bench),
        "Information ratio": information_ratio(r, bench),
        "Excess CAGR vs SPY": cagr(r) - cagr(bench),
    }
    if turnover is not None:
        out["Turnover (annual, one-way)"] = float(turnover.reindex(r.index).sum() / (len(r) / A))
    if costs is not None:
        out["Cost drag (annual)"] = float(costs.reindex(r.index).sum() / (len(r) / A))
    return out


def factor_alpha(excess: pd.Series, factors: pd.DataFrame, lags: int = 3) -> dict[str, float]:
    """OLS of monthly excess returns on factors with Newey-West standard errors.

    Returns annualized alpha (12 x monthly intercept), its HAC t-stat, R-squared and month count.
    """
    df = pd.concat([excess.rename("y"), factors], axis=1).dropna()
    n = len(df)
    if n < factors.shape[1] + 6:
        return {"alpha": np.nan, "t": np.nan, "r2": np.nan, "months": n}
    y = df["y"].to_numpy()
    X = np.column_stack([np.ones(n), df.drop(columns="y").to_numpy()])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    xe = X * e[:, None]
    S = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = xe[lag:].T @ xe[:-lag]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = float(np.sqrt(cov[0, 0]))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return {"alpha": float(b[0] * 12), "t": float(b[0] / se) if se > 0 else np.nan, "r2": float(r2), "months": n}
