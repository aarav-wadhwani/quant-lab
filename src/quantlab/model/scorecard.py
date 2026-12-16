"""Per-family models and the conviction scorecard.

Mirrors the Copper Scorecard workflow: one small model per signal family, VIF pruning inside each
training window, family weights re-set on a fixed schedule from trailing out-of-sample skill, and a
0 to 100 conviction score per asset per day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


def vif_prune(Z: np.ndarray, threshold: float) -> list[int]:
    """Iteratively drop the column with the largest variance inflation factor above threshold."""
    keep = list(range(Z.shape[1]))
    while len(keep) > 1:
        c = np.corrcoef(Z[:, keep], rowvar=False)
        try:
            vif = np.diag(np.linalg.inv(c))
        except np.linalg.LinAlgError:
            vif = np.full(len(keep), np.inf)
        worst = int(np.argmax(vif))
        if vif[worst] <= threshold:
            break
        keep.pop(worst)
    return keep


@dataclass
class FamilyModel:
    cols: list[int]
    mean: np.ndarray
    std: np.ndarray
    kind: str
    coef: np.ndarray | None = None
    intercept: float = 0.0
    booster: object | None = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X[:, self.cols] - self.mean) / self.std
        Z = np.nan_to_num(Z, nan=0.0)  # missing feature -> training mean
        if self.kind == "ridge":
            return Z @ self.coef + self.intercept
        if self.kind == "logistic":
            # P(up) mapped back to label units: (2p - 1) times the typical label magnitude
            return (2 * self.booster.predict_proba(Z)[:, 1] - 1) * self.intercept
        return self.booster.predict(Z)


def fit_family(X: np.ndarray, y: np.ndarray, cfg: dict) -> FamilyModel | None:
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]
    if len(y) < 500:
        return None
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    cols = vif_prune(Z, cfg["vif_threshold"]) if Z.shape[1] > 1 else [0]
    Z = Z[:, cols]
    kind = cfg["kind"]
    if kind == "ridge":
        a = cfg["ridge_alpha"]
        ym = y.mean()
        coef = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - ym))
        return FamilyModel(cols, mean[cols], std[cols], kind, coef=coef, intercept=float(ym))
    if kind == "lgbm":
        import lightgbm as lgb

        booster = lgb.LGBMRegressor(
            n_estimators=150, learning_rate=0.03, num_leaves=8, max_depth=3, min_child_samples=300,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1,
            n_jobs=1, random_state=0,
        )
        booster.fit(Z, y)
        return FamilyModel(cols, mean[cols], std[cols], kind, booster=booster)
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=0.05, max_iter=300)
        clf.fit(Z, (y > 0).astype(int))
        return FamilyModel(cols, mean[cols], std[cols], kind, booster=clf, intercept=float(np.abs(y).mean()))
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(
            n_estimators=40, max_depth=4, min_samples_leaf=200, max_features=0.7, max_samples=0.3,
            n_jobs=1, random_state=0,
        )
        rf.fit(Z, y)
        return FamilyModel(cols, mean[cols], std[cols], kind, booster=rf)
    if kind == "mlp":
        from sklearn.neural_network import MLPRegressor

        mlp = MLPRegressor(
            hidden_layer_sizes=(16,), alpha=1.0, learning_rate_init=2e-3, batch_size=512, max_iter=40,
            tol=1e-3, early_stopping=True, validation_fraction=0.15, n_iter_no_change=4, random_state=0,
        )
        mlp.fit(Z, y)
        return FamilyModel(cols, mean[cols], std[cols], kind, booster=mlp)
    raise ValueError(f"unknown model kind {kind}")


def cross_sectional_ic(pred: pd.Series, y: pd.Series) -> float:
    """Mean daily Spearman rank correlation between predictions and realized labels."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    if df.empty:
        return np.nan
    ranks = df.groupby(level="date").rank()
    ok = df.groupby(level="date")["y"].transform("size") >= 5
    ranks = ranks[ok]
    if ranks.empty:
        return np.nan
    daily = ranks.groupby(level="date").apply(lambda g: g["p"].corr(g["y"]))
    return float(daily.mean())


def family_weights(ics: dict[str, float]) -> dict[str, float]:
    """Weight families by positive trailing IC; equal weights when no family shows skill."""
    pos = {k: max(v, 0.0) if np.isfinite(v) else 0.0 for k, v in ics.items()}
    total = sum(pos.values())
    if total <= 0:
        return {k: 1.0 / len(ics) for k in ics}
    return {k: v / total for k, v in pos.items()}


def conviction(combined: pd.Series, history: pd.Series) -> pd.Series:
    """Map predictions to 0..100 using the dispersion of past predictions (50 = no view)."""
    sd = history.std()
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(50.0, index=combined.index)
    return pd.Series(100 * norm.cdf(combined.to_numpy() / sd), index=combined.index)
