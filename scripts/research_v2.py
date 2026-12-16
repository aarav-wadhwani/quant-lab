"""Run the pre-registered research v2 grid, log every trial, select on development, check validation.

    python scripts/research_v2.py run        # all 20 trials -> reports/v2/
"""

from __future__ import annotations

import itertools
import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from quantlab.backtest.metrics import factor_alpha, summary
from quantlab.config import ROOT
from quantlab.data.factors import FACTORS, monthly_factors
from quantlab.features.registry import hold_returns
from quantlab.v2.data import asset_classes, load_v2_config, load_v2_inputs, universes
from quantlab.v2.overfit import deflated_sharpe, pbo_cscv
from quantlab.v2.portfolio import combine, simulate
from quantlab.v2.signals import build_signals, residual_label

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "v2"
CACHE = ROOT / "data" / "raw_v2"


ARMS = {
    "A": {"beta_bounds": [0.98, 1.02]},
    "B": {"beta_bounds": [0.98, 1.02], "long_short": {"max_short_name": 0.10, "max_short_total": 0.30, "borrow_bps": 50}},
}


def _cfg(arm, h: int = 5):
    cfg = load_v2_config()
    if arm:
        cfg["protocol"].update(ARMS[arm])
    cfg["protocol"]["label_horizon"] = h
    return cfg


def _sig_file(uni: str, h: int):
    return CACHE / (f"signals_{uni}.pkl" if h == 5 else f"signals_{uni}_h{h}.pkl")


def _scores(args):
    uni, method, h = args
    S, lab = pickle.load(open(_sig_file(uni, h), "rb"))
    idx = S["_beta"].index
    dates = idx[idx >= "2010-01-01"][::h]
    return (uni, method), combine(S, lab, method, dates, h)


def _sim(args):
    uni, method, te, scores, arm, h = args
    cfg = _cfg(arm, h)
    U = universes(cfg)
    S, _ = pickle.load(open(_sig_file(uni, h), "rb"))
    panel = pickle.load(open(CACHE / "panel_broad.pkl", "rb")).select(U[uni])
    hr = hold_returns(panel)
    res = simulate(scores, S, panel, cfg, U[uni], te, "2010-01-01", hr)
    return (uni, method, te), res


def monthly_alpha(r: pd.Series, fac: pd.DataFrame) -> dict:
    m = (1 + r).groupby(r.index.to_period("M").strftime("%Y-%m")).prod() - 1
    ex = m - fac["rf"].reindex(m.index)
    return factor_alpha(ex, fac[FACTORS].reindex(m.index))


def run(refresh: bool = False, arm: str | None = None, h: int = 5):
    cfg = _cfg(arm, h)
    tag = (f"_{arm}" if arm else "") + ("" if h == 5 else f"_h{h}")
    P = cfg["protocol"]
    U = universes(cfg)
    cls = asset_classes(cfg)
    inp = load_v2_inputs(cfg, U["broad"], refresh=refresh)
    pickle.dump(inp.panel, open(CACHE / "panel_broad.pkl", "wb"))  # workers read this; only the parent touches the cache
    for uni in P["universe_grid"]:
        sub = type(inp)(inp.panel.select(U[uni]), inp.curve, inp.baa_spread, inp.fx_rates, inp.div_yield)
        S = build_signals(sub, U[uni], cls)
        pickle.dump((S, residual_label(sub, S["_beta"], h)), open(_sig_file(uni, h), "wb"))
    grid = [(u, m, h) for u, m in itertools.product(P["universe_grid"], P["combiners"])]
    with ProcessPoolExecutor(5) as ex:
        scores = dict(ex.map(_scores, grid))
    jobs = [(u, m, te, scores[(u, m)], arm, h) for (u, m, _) in grid for te in P["te_grid"]]
    with ProcessPoolExecutor(6) as ex:
        results = dict(ex.map(_sim, jobs))
    hr = hold_returns(inp.panel)
    spy = hr["SPY"]
    fac = monthly_factors(inp.panel.close, CACHE)
    periods = {"dev": P["dev"], "validation": P["validation"], "holdout_seen": [P["holdout_seen"][0], None]}
    rows, nets = [], {}
    for (u, m, te), res in results.items():
        name = ("" if h == 5 else f"h{h}|") + (f"{arm}|" if arm else "") + f"{u}|{m}|te{int(te * 100)}"
        nets[name] = res["net"]
        row = {"trial": name, "horizon": h, "universe": u, "combiner": m, "te_budget": te}
        for p, (a, b) in periods.items():
            r = res["net"].loc[a:b]
            s = summary(r, spy.reindex(r.index))
            fa = monthly_alpha(r, fac)
            yrs = len(r) / 252
            row.update({f"{p}_{k}": v for k, v in {
                "cagr": s["CAGR"], "sharpe": s["Sharpe"], "mdd": s["Max drawdown"], "ir": s["Information ratio"],
                "excess": s["Excess CAGR vs SPY"], "te": s["Tracking error"], "beta": s["Beta vs SPY"],
                "alpha6": fa["alpha"], "alpha6_t": fa["t"], "turnover": res["turnover"].loc[a:b].sum() / yrs,
                "cost": (res["slip"] + res["half"]).loc[a:b].sum() / yrs}.items()})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("dev_ir", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"trials{tag}.csv", index=False)
    pd.DataFrame(nets).to_parquet(OUT / f"trial_returns{tag}.parquet")
    pickle.dump(results, open(CACHE / f"trial_results{tag}.pkl", "wb"))
    if arm:
        return
    # SPY reference per period
    ref = {}
    for p, (a, b) in periods.items():
        r = spy.loc[a:b].dropna()
        s = summary(r, r)
        ref[p] = {"cagr": s["CAGR"], "sharpe": s["Sharpe"], "mdd": s["Max drawdown"]}
    # selection on development only
    best = df.iloc[0]
    act = pd.DataFrame(nets).sub(spy, axis=0)
    a, b = P["dev"][0], P["validation"][1]
    M = act.loc[a:b].dropna().to_numpy()
    pbo = pbo_cscv(M, 16)
    dev_act = act.loc[P["dev"][0]:P["dev"][1]]
    srs = (dev_act.mean() / dev_act.std()).to_numpy()
    dsr_dev = deflated_sharpe(dev_act[best["trial"]].to_numpy(), srs)
    val_act = act.loc[P["validation"][0]:P["validation"][1]]
    dsr_val = deflated_sharpe(val_act[best["trial"]].to_numpy(), (val_act.mean() / val_act.std()).to_numpy())
    G = P["gates"]
    gates = {
        "validation IR > {:.1f}".format(G["min_validation_ir"]): bool(best["validation_ir"] > G["min_validation_ir"]),
        "validation Sharpe >= SPY": bool(best["validation_sharpe"] >= ref["validation"]["sharpe"]),
        "validation max DD within 5 pts of SPY": bool(best["validation_mdd"] >= ref["validation"]["mdd"] - G["max_dd_slack"]),
        "PBO < {:.1f}".format(G["max_pbo"]): bool(pbo["pbo"] < G["max_pbo"]),
    }
    verdict = {"selected": best["trial"], "selected_on": "highest development IR", "gates": gates,
               "passed": all(gates.values()), "pbo": pbo, "dsr_dev": dsr_dev, "dsr_validation": dsr_val,
               "spy": ref, "n_trials": len(df)}
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float))
    print(json.dumps(verdict, indent=2, default=float))


FROZEN = {
    "v2_prereg": ("", "base|lgbm|te3", "v2 pre-registered pick (failed)",
                  "Research v2 as first pre-registered: 18 signals, LightGBM combiner, long-only, beta 0.9-1.1, 3% TE. Failed validation. Full portfolio: set the SPY core to 0% to see it alone."),
    "v2_longonly": ("_A", "A|base|equal|te6", "v2 long-only, beta 1",
                    "Amendment 2 arm A: 18 equal-weight signals, long-only, beta held at 1, 6% TE budget, Ledoit-Wolf risk model, convex optimizer. Full portfolio: set the SPY core to 0% to see it alone."),
    "v2_13030": ("_B", "B|base|equal|te6", "v2 130/30, beta 1",
                 "Amendment 2 arm B (research only, not deployable with fractional orders): 18 equal-weight signals, 130/30 with 50 bps borrow, beta held at 1, 6% TE. Selected on development only. Full portfolio: set the SPY core to 0% to see it alone."),
}


def freeze():
    """Write gross / slippage / half-spread series of the frozen v2 portfolios for the Model Lab."""
    cols = {}
    meta = {}
    for key, (tag, trial, label, desc) in FROZEN.items():
        res = pickle.load(open(CACHE / f"trial_results{tag}.pkl", "rb"))
        parts = trial.split("|")[-3:]
        r = res[(parts[0], parts[1], int(parts[2][2:]) / 100)]
        for f in ("gross", "slip", "half"):
            cols[f"{key}:{f}"] = r[f]
        meta[key] = {"label": label, "desc": desc, "trial": trial}
    pd.DataFrame(cols).to_parquet(OUT / "lab_series.parquet")
    (OUT / "lab_meta.json").write_text(json.dumps(meta, indent=2))
    print("froze", list(FROZEN))


def freeze_horizon(h: int):
    """Frozen-config (base|equal|te6) portfolios of arms A and B at horizon h, for that horizon's Lab page."""
    cols, meta = {}, {}
    for key, arm, label in [("v2_longonly", "A", "long-only, beta 1"), ("v2_13030", "B", "130/30, beta 1")]:
        res = pickle.load(open(CACHE / f"trial_results_{arm}_h{h}.pkl", "rb"))
        r = res[("base", "equal", 0.06)]
        for f in ("gross", "slip", "half"):
            cols[f"{key}:{f}"] = r[f]
        meta[key] = {"label": f"v2 {label} ({h}-day)", "trial": f"h{h}|{arm}|base|equal|te6",
                     "desc": f"Research v2 arm {arm} frozen configuration rebuilt at a {h}-session horizon "
                             "(Amendment 3, informational). Full portfolio: set the SPY core to 0% to see it alone."}
    pd.DataFrame(cols).to_parquet(OUT / f"lab_series_h{h}.parquet")
    (OUT / f"lab_meta_h{h}.json").write_text(json.dumps(meta, indent=2))
    print("froze horizon", h)


def amend3():
    """Horizon comparison (Amendment 3): like-for-like frozen config, best per horizon, PBO over all trials."""
    cfg = load_v2_config()
    P = cfg["protocol"]
    panel = pickle.load(open(CACHE / "panel_broad.pkl", "rb"))
    spy = hold_returns(panel)["SPY"]
    frames = []
    for f, h in [("trials.csv", 5), ("trials_A.csv", 5), ("trials_B.csv", 5), ("trials_A_h1.csv", 1),
                 ("trials_B_h1.csv", 1), ("trials_A_h21.csv", 21), ("trials_B_h21.csv", 21)]:
        d = pd.read_csv(OUT / f)
        d["horizon"] = h
        d["arm"] = "pre" if f == "trials.csv" else f.split("_")[1].split(".")[0]
        frames.append(d)
    allt = pd.concat(frames, ignore_index=True)
    rets = pd.concat([pd.read_parquet(OUT / f) for f in sorted(p.name for p in OUT.glob("trial_returns*.parquet"))], axis=1)
    act = rets.sub(spy, axis=0)
    pbo = pbo_cscv(act.loc[P["dev"][0]:P["validation"][1]].dropna().to_numpy(), 16)
    cols = ["horizon", "arm", "dev_ir", "dev_excess", "validation_ir", "validation_excess", "validation_sharpe",
            "holdout_seen_ir", "holdout_seen_excess", "dev_turnover", "dev_cost"]
    like = allt[(allt.universe == "base") & (allt.combiner == "equal") & (allt.te_budget == 0.06) & allt.arm.isin(["A", "B"])]
    like = like[cols].sort_values(["arm", "horizon"])
    like.to_csv(OUT / "horizons_like_for_like.csv", index=False)
    best = (allt[allt.arm.isin(["A", "B"])].sort_values("dev_ir", ascending=False).groupby("horizon").head(1)
            [["horizon", "trial", "dev_ir", "validation_ir", "holdout_seen_ir"]].sort_values("horizon"))
    out = {"n_trials_total": int(rets.shape[1]), "pbo_all": pbo,
           "like_for_like_base_equal_te6": like.round(4).to_dict(orient="records"),
           "best_dev_trial_per_horizon": best.round(4).to_dict(orient="records"),
           "note": "Validation and holdout were seen before this amendment: all numbers are informational."}
    (OUT / "verdict_amend3.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


def amend2():
    """Selection among Amendment 2 trials on development; PBO and DSR over all 60 trials."""
    cfg = load_v2_config()
    P = cfg["protocol"]
    panel = pickle.load(open(CACHE / "panel_broad.pkl", "rb"))
    spy = hold_returns(panel)["SPY"]
    new = pd.concat([pd.read_csv(OUT / "trials_A.csv"), pd.read_csv(OUT / "trials_B.csv")]).sort_values("dev_ir", ascending=False)
    allr = pd.concat([pd.read_parquet(OUT / f) for f in ["trial_returns.parquet", "trial_returns_A.parquet", "trial_returns_B.parquet"]], axis=1)
    act = allr.sub(spy, axis=0)
    M = act.loc[P["dev"][0]:P["validation"][1]].dropna().to_numpy()
    pbo_all = pbo_cscv(M, 16)
    newcols = list(new["trial"])
    pbo_new = pbo_cscv(act.loc[P["dev"][0]:P["validation"][1], newcols].dropna().to_numpy(), 16)
    best = new.iloc[0]
    dev_act = act.loc[P["dev"][0]:P["dev"][1]]
    srs = (dev_act.mean() / dev_act.std()).to_numpy()
    val_act = act.loc[P["validation"][0]:P["validation"][1]]
    out = {"selected": best["trial"], "selected_on": "highest development IR among 40 Amendment 2 trials",
           "best_per_arm": {a: new[new.trial.str.startswith(a + "|")].iloc[0]["trial"] for a in "AB"},
           "dev_ir": best["dev_ir"], "validation_ir_informational": best["validation_ir"],
           "pbo_all_60": pbo_all, "pbo_amendment_40": pbo_new,
           "dsr_dev_n60": deflated_sharpe(dev_act[best["trial"]].to_numpy(), srs),
           "dsr_validation_n60": deflated_sharpe(val_act[best["trial"]].to_numpy(), (val_act.mean() / val_act.std()).to_numpy()),
           "n_trials_total": allr.shape[1]}
    (OUT / "verdict_amend2.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    arm = next((a.split("=")[1] for a in sys.argv if a.startswith("--arm=")), None)
    hz = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--horizon=")), 5))
    {"run": lambda: run(refresh="--refresh" in sys.argv, arm=arm, h=hz), "amend3": lambda: amend3(), "freeze_h": lambda: freeze_horizon(hz), "amend2": lambda: amend2(), "freeze": lambda: freeze()}[sys.argv[1]]()
