"""Signal combination, Ledoit-Wolf risk model, tracking-error optimizer (cvxpy) and cost-aware simulation."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from quantlab.v2.diagnostics import rank_ic
from quantlab.v2.signals import BENCH, CATEGORIES, SIGNALS, zscore_xs

GAP = 6  # a 5-session label is known 6 sessions after its decision date (h + 1 in general)


def _refit_every(h: int) -> int:
    """Rebalances between refits: about every 20 sessions (Amendment 3); 4 at h = 5."""
    return max(1, -(-20 // h))


# ---------- combiners: each returns z-scored combined scores on the rebalance dates ----------

def _stack(S: dict, d) -> pd.DataFrame:
    return pd.DataFrame({k: S[k].loc[d] for k in SIGNALS})


def combine(S: dict, label: pd.DataFrame, method: str, dates: pd.DatetimeIndex, h: int = 5) -> pd.DataFrame:
    idx = S[SIGNALS[0]].index
    cols = S[SIGNALS[0]].columns
    if method == "equal":
        tot = sum(S[k].fillna(0) for k in SIGNALS)
        cnt = sum(S[k].notna().astype(float) for k in SIGNALS)
        return zscore_xs((tot / cnt.replace(0, np.nan)).loc[dates])
    if method == "category":
        cats = []
        for names in CATEGORIES.values():
            t = sum(S[k].fillna(0) for k in names)
            n = sum(S[k].notna().astype(float) for k in names)
            cats.append(zscore_xs(t / n.replace(0, np.nan)))
        tot = sum(c.fillna(0) for c in cats)
        cnt = sum(c.notna().astype(float) for c in cats)
        return zscore_xs((tot / cnt.replace(0, np.nan)).loc[dates])
    if method == "ic_weighted":
        ics = pd.DataFrame({k: rank_ic(S[k], label) for k in SIGNALS}).shift(h + 1)
        trail = ics.rolling(504, min_periods=252).mean()
        out = pd.DataFrame(index=dates, columns=cols, dtype=float)
        w = pd.Series(1 / len(SIGNALS), index=SIGNALS)
        for i, d in enumerate(dates):
            if i % _refit_every(h) == 0:  # refresh about every 20 sessions
                m = trail.loc[d].clip(lower=0).fillna(0)
                eq = pd.Series(1 / len(SIGNALS), index=SIGNALS)
                w = 0.5 * eq + 0.5 * (m / m.sum() if m.sum() > 0 else eq)
            x = _stack(S, d)
            out.loc[d] = (x.fillna(0) @ w) / (x.notna() @ w).replace(0, np.nan)
        return zscore_xs(out)
    if method in ("ridge", "lgbm"):
        return _ml_combine(S, label, method, dates, idx, h)
    raise ValueError(method)


def _ml_combine(S, label, method, dates, idx, h: int = 5) -> pd.DataFrame:
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge

    vol = S["_resid_vol"] * np.sqrt(h)
    gap = h + 1
    y_all = (label / vol).clip(-5, 5)
    X_all = pd.concat({k: S[k] for k in SIGNALS}, axis=1)  # columns (signal, ticker)
    cols = S[SIGNALS[0]].columns
    pos = {d: i for i, d in enumerate(idx)}
    out = pd.DataFrame(index=dates, columns=cols, dtype=float)
    model = None
    for j, d in enumerate(dates):
        if j % _refit_every(h) == 0:
            i = pos[d]
            lo, hi = max(0, i - gap - 756), i - gap
            if hi - lo < 252:
                continue
            sl = idx[lo:hi]
            X = X_all.loc[sl].stack(level=1, future_stack=True)
            y = y_all.loc[sl].stack(future_stack=True).reindex(X.index)
            ok = y.notna() & X.notna().sum(axis=1).ge(9)
            X, y = X[ok].fillna(0)[SIGNALS].to_numpy(), y[ok].to_numpy()
            if method == "ridge":
                model = Ridge(alpha=10.0).fit(X, y)
            else:
                model = LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=500,
                                      subsample=0.7, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                      n_jobs=2).fit(X, y)
        if model is None:
            continue
        x = _stack(S, d)
        ok = x.notna().sum(axis=1).ge(9)
        p = pd.Series(np.nan, index=cols)
        if ok.any():
            p[ok] = model.predict(x[ok].fillna(0)[SIGNALS].to_numpy())
        out.loc[d] = p
    return zscore_xs(out)


# ---------- optimizer ----------

class TEOptimizer:
    """max alpha.w - (cost/amort).|w - w0|  s.t. long-only, fully invested, caps, beta band, TE <= budget."""

    def __init__(self, tickers: list[str], te: float, max_w: float, beta_bounds, amort: float = 4.0,
                 long_short: dict | None = None, hold_days: int = 5):
        n = len(tickers)
        self.tickers = tickers
        self.b = np.array([1.0 if t == BENCH else 0.0 for t in tickers])
        self.ls = long_short
        self.wl = cp.Variable(n, nonneg=True)
        self.ws = cp.Variable(n, nonneg=True)
        self.w = self.wl - self.ws
        self.alpha = cp.Parameter(n)
        self.beta = cp.Parameter(n)
        self.cost = cp.Parameter(n, nonneg=True)
        self.w0 = cp.Parameter(n)
        self.ub = cp.Parameter(n, nonneg=True)
        self.L = cp.Parameter((n, n))
        obj = self.alpha @ self.w - cp.sum(cp.multiply(self.cost / amort, cp.abs(self.w - self.w0)))
        self.short_ub = cp.Parameter(n, nonneg=True)
        if long_short:
            # borrow paid over one rebalance interval (Correction 2: was fixed at 5 days)
            obj = obj - long_short["borrow_bps"] / 1e4 / 252 * hold_days * cp.sum(self.ws)
            short_cons = [self.ws <= self.short_ub, cp.sum(self.ws) <= long_short["max_short_total"],
                          cp.sum(self.wl) <= 1 + long_short["max_short_total"]]
        else:
            short_cons = [self.ws == 0]
        cons = short_cons + [cp.sum(self.w) == 1, self.wl <= self.ub,
                self.beta @ self.w >= beta_bounds[0], self.beta @ self.w <= beta_bounds[1],
                cp.norm(self.L.T @ (self.w - self.b)) * np.sqrt(252) <= te]
        self.prob = cp.Problem(cp.Maximize(obj), cons)
        self.max_w = max_w

    def solve(self, alpha, beta, cost, w0, elig, cov, shortable=None) -> np.ndarray:
        n = len(self.tickers)
        ub = np.where(elig, self.max_w, 0.0)
        ub[self.b == 1] = 1.0
        C = cov.copy()
        C[~elig, :] = 0
        C[:, ~elig] = 0
        C[~elig, ~elig] = 1e-8
        L = np.linalg.cholesky(C + 1e-10 * np.eye(n))
        self.alpha.value, self.beta.value, self.cost.value = alpha, beta, cost
        self.w0.value, self.ub.value, self.L.value = w0, ub, L
        su = np.where(elig, self.ls["max_short_name"] if self.ls else 0.0, 0.0)
        su[self.b == 1] = 0.0
        if shortable is not None:
            su = np.where(shortable, su, 0.0)
        self.short_ub.value = su
        try:
            self.prob.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            return w0
        if self.w.value is None or self.prob.status not in ("optimal", "optimal_inaccurate"):
            return w0
        w = np.asarray(self.w.value).copy()
        w[np.abs(w) < 1e-4] = 0
        if not self.ls:
            w = np.clip(w, 0, None)
        return w / w.sum()


# ---------- one rebalance (shared by the backtest and the live paper track) ----------

def rebalance_target(opt: TEOptimizer, d, score_row: pd.Series, S: dict, rets: pd.DataFrame, pos_i: int,
                     P: dict, tickers: list[str], cost: np.ndarray, w: np.ndarray, shortable=None) -> np.ndarray:
    win = rets.iloc[max(0, pos_i - P["cov_window"] + 1): pos_i + 1]
    elig = (win.notna().sum() >= P["cov_window"] - 5).to_numpy() & score_row.reindex(tickers).notna().to_numpy()
    elig[tickers.index(BENCH)] = True
    cov = np.zeros((len(tickers), len(tickers)))
    sub = win.loc[:, elig].fillna(0.0)
    cov[np.ix_(elig, elig)] = LedoitWolf().fit(sub.to_numpy()).covariance_
    sc = score_row.reindex(tickers).fillna(0.0).to_numpy().copy()
    rvol = S["_resid_vol"].reindex(columns=tickers).loc[d].fillna(0).to_numpy()
    alpha = P["assumed_ic"] * rvol * np.sqrt(P.get("label_horizon", 5)) * sc
    alpha[tickers.index(BENCH)] = 0.0
    b = S["_beta"].reindex(columns=tickers).loc[d].fillna(0).to_numpy().copy()
    b[tickers.index(BENCH)] = 1.0
    return opt.solve(alpha, b, cost, w, elig, cov, shortable)


# ---------- simulation ----------

def simulate(scores: pd.DataFrame, S: dict, panel, cfg: dict, tickers: list[str], te: float,
             start: str, hr: pd.DataFrame) -> dict[str, pd.Series | pd.DataFrame]:
    P = cfg["protocol"]
    costs = cfg["costs"]
    hs = np.array([costs["half_spread_bps"].get(t, costs["default_half_spread_bps"]) for t in tickers]) / 1e4
    slip = costs["slippage_bps"] / 1e4
    ls = P.get("long_short")
    opt = TEOptimizer(tickers, te, P["max_weight"], P["beta_bounds"], amort=20 / P.get("label_horizon", 5), long_short=ls,
                      hold_days=P.get("label_horizon", 5))
    borrow = ls["borrow_bps"] / 1e4 / 252 if ls else 0.0
    idx = hr.loc[start:].dropna(subset=[BENCH]).index
    rets = np.log(panel.close[tickers]).diff()
    H = hr[tickers].reindex(idx).fillna(0.0).to_numpy()
    w = np.array([1.0 if t == BENCH else 0.0 for t in tickers])
    gross, c_slip, c_half, turn = (np.zeros(len(idx)) for _ in range(4))
    W = np.zeros((len(idx), len(tickers)))
    rebal = set(scores.index)
    pos = {d: i for i, d in enumerate(panel.index)}
    for k, d in enumerate(idx):
        if d in rebal:
            new = rebalance_target(opt, d, scores.loc[d], S, rets, pos[d], P, tickers, hs + slip, w)
            dw = np.abs(new - w)
            c_slip[k], c_half[k], turn[k] = slip * dw.sum(), (hs * dw).sum(), dw.sum()
            w = new
        W[k] = w
        g = float(w @ H[k])
        gross[k] = g - borrow * float(np.clip(-w, 0, None).sum())
        w = w * (1 + H[k]) / (1 + g) if (1 + g) != 0 else w
    def s(a):
        return pd.Series(a, idx)
    return {"gross": s(gross), "slip": s(c_slip), "half": s(c_half), "net": s(gross - c_slip - c_half),
            "turnover": s(turn), "weights": pd.DataFrame(W, idx, tickers)}
