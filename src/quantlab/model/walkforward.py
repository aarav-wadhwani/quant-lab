"""Walk-forward engine: refit on a rolling window every day, predict the next holding period.

At the close of day t the model may only train on labels already realized. The label for day s
needs open[s+1+h], so the training window ends at t - (h + 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantlab.features.registry import FeatureSet, label_gap
from quantlab.model.scorecard import (
    conviction,
    cross_sectional_ic,
    family_weights,
    fit_family,
)


@dataclass
class WalkForwardResult:
    family_preds: pd.DataFrame          # index (date, ticker), one column per family
    combined: pd.Series                 # index (date, ticker)
    conviction: pd.Series               # index (date, ticker), 0..100
    weights_history: pd.DataFrame       # date x family
    meta: dict = field(default_factory=dict)


def run_walkforward(fs: FeatureSet, y: pd.Series, cfg: dict, start: str, end: str | None = None,
                    verbose: bool = False) -> WalkForwardResult:
    mcfg = cfg["model"]
    X = fs.X
    y = y.reindex(X.index)
    sessions = fs.eligible.index
    pos_of = pd.Series(np.arange(len(sessions)), index=sessions)
    row_pos = pos_of.reindex(X.index.get_level_values("date")).to_numpy()
    Xv, yv = X.to_numpy(dtype=float), y.to_numpy(dtype=float)
    col_idx = {c: i for i, c in enumerate(X.columns)}
    fam_cols = {f: [col_idx[c] for c in cols] for f, cols in fs.families.items()}

    end_ts = pd.Timestamp(end) if end else sessions[-1]
    decision_days = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= end_ts)]
    window, gap = mcfg["train_window"], label_gap(mcfg["label_horizon"])

    models: dict[str, object] = {}
    weights = {f: 1.0 / len(fam_cols) for f in fam_cols}
    preds_rows, w_hist = [], {}
    pred_store: dict[str, list[pd.Series]] = {f: [] for f in fam_cols}
    combined_store: list[pd.Series] = []
    last_fit = -10**9
    last_reweight = -10**9

    for k, t in enumerate(decision_days):
        i = int(pos_of[t])
        lo_pos, hi_pos = i - gap - window + 1, i - gap
        if hi_pos < 0:
            continue
        if i - last_fit >= mcfg["retrain_every"]:
            a, b = np.searchsorted(row_pos, lo_pos, "left"), np.searchsorted(row_pos, hi_pos, "right")
            for f, cols in fam_cols.items():
                m = fit_family(Xv[a:b][:, cols], yv[a:b], mcfg)
                if m is not None:
                    models[f] = m
            last_fit = i
        a, b = np.searchsorted(row_pos, i, "left"), np.searchsorted(row_pos, i, "right")
        if b == a or not models:
            continue
        idx = X.index[a:b]
        fam_pred = {}
        for f, cols in fam_cols.items():
            if f in models:
                p = pd.Series(models[f].predict(Xv[a:b][:, cols]), index=idx)
                fam_pred[f] = p
                pred_store[f].append(p)

        if i - last_reweight >= mcfg["family_reweight_every"] and len(pred_store[next(iter(fam_cols))]) > 20:
            lb_start = sessions[max(0, i - mcfg["family_ic_lookback"])]
            known_end = sessions[i - gap]
            ics = {}
            for f in fam_cols:
                hist = pd.concat(pred_store[f][-(mcfg["family_ic_lookback"] + gap + 1):])
                d = hist.index.get_level_values("date")
                hist = hist[(d >= lb_start) & (d <= known_end)]
                ics[f] = cross_sectional_ic(hist, y.reindex(hist.index))
            weights = family_weights(ics)
            last_reweight = i
        w_hist[t] = weights

        comb = sum(weights[f] * fam_pred[f] for f in fam_pred)
        combined_store.append(comb)
        recent = pd.concat(combined_store[-252:])
        preds_rows.append(conviction(comb, recent))
        if verbose and k % 250 == 0:
            print(f"  {t.date()}  fitted families={len(models)}  weights=" +
                  ", ".join(f"{f}:{w:.2f}" for f, w in weights.items()))

    family_preds = pd.concat({f: pd.concat(v) for f, v in pred_store.items() if v}, axis=1)
    return WalkForwardResult(
        family_preds=family_preds,
        combined=pd.concat(combined_store).rename("pred"),
        conviction=pd.concat(preds_rows).rename("conviction"),
        weights_history=pd.DataFrame(w_hist).T,
    )
