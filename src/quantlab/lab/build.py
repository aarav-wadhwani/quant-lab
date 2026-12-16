"""Builds every Model Lab strategy, simulates it, and exports the data behind site/lab.html.

Each strategy is reduced to a *sleeve-only* portfolio (the sleeve scaled to 100%, unallocated capital
in SPY). The page then forms  total = c * SPY + (1 - c) * sleeve  for any core weight c, and blends
sleeves of different strategies with slider weights (a daily-rebalanced portfolio of portfolios).
Gross returns and the two cost components are exported separately so the page can re-price
trading costs (holding the trades fixed).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantlab.backtest import benchmarks as B
from quantlab.backtest.engine import simulate
from quantlab.backtest.metrics import factor_alpha, summary
from quantlab.config import ROOT, load_config, sleeve_universe
from quantlab.data.factors import FACTORS, monthly_factors
from quantlab.features.registry import forward_returns, hold_returns, label_gap
from quantlab.model.pricing import build_targets
from quantlab.pipeline import load_inputs

HORIZONS = [1, 5, 21]


def lab_dir(h: int):
    return ROOT / "data" / "lab" if h == 5 else ROOT / "data" / "lab" / f"h{h}"


def out_path(h: int):
    return ROOT / "site" / "data" / ("lab.json" if h == 5 else f"lab_h{h}.json")


def report_dir(h: int):
    return ROOT / "reports" / "lab" if h == 5 else ROOT / "reports" / "lab" / f"h{h}"


def horizon_cfg(cfg: dict, h: int) -> dict:
    """Pre-registered horizon settings (Amendment 3): label, hurdle hold period and smoothing all = h."""
    cfg["model"]["label_horizon"] = h
    cfg["portfolio"]["hold_horizon_days"] = h
    cfg["portfolio"]["signal_halflife"] = h
    return cfg


LAB = lab_dir(5)
OUT = out_path(5)
REPORT = report_dir(5)

MODEL_META = {
    "ridge": ("Ridge", "Linear model with L2 shrinkage; the simplest learner."),
    "logistic": ("Logistic", "Classifies up vs down; probability mapped back to return units."),
    "rf": ("Random forest", "40 shallow trees on 30% subsamples (bagging)."),
    "lgbm": ("LightGBM", "Gradient-boosted trees. The production model, chosen on research data."),
    "mlp": ("MLP neural net", "One hidden layer of 16 units, weight decay, early stopping."),
}
FAMILIES = ["momentum", "volatility", "volume", "cross_asset", "macro", "curve"]


# ---------------------------------------------------------------- signals
def daily_ic(signal: pd.Series, y: pd.Series) -> pd.Series:
    df = pd.concat([signal.rename("s"), y.rename("y")], axis=1).dropna()
    r = df.groupby(level="date").rank()
    n = df.groupby(level="date")["y"].transform("size")
    r = r[n >= 5]
    return r.groupby(level="date").apply(lambda g: g["s"].corr(g["y"])).rename("ic")


def scale_series(ref: pd.Series) -> pd.Series:
    """Causal unit scale: trailing 252-day average of the reference signal's cross-sectional std."""
    xs = ref.groupby(level="date").std()
    return xs.rolling(252, min_periods=20).mean()


def xs_z(s: pd.Series) -> pd.Series:
    g = s.groupby(level="date")
    return (s - g.transform("mean")) / g.transform("std")


def build_signals(fs, y, cfg) -> dict[str, pd.Series]:
    sig: dict[str, pd.Series] = {}
    raw = {m: pd.read_parquet(LAB / f"{m}.parquet") for m in MODEL_META if (LAB / f"{m}.parquet").exists()}
    for m, df in raw.items():
        sig[m] = df["combined"]
    models = list(raw)
    aligned = pd.concat({m: sig[m] for m in models}, axis=1).dropna()

    # Signal-level ensembles
    sig["ens_mean"] = aligned.mean(axis=1)
    scale = scale_series(sig["ens_mean"])
    dates = aligned.index.get_level_values("date")
    ranks = aligned.groupby(level="date").rank(pct=True)
    n = aligned.groupby(level="date")[models[0]].transform("size")
    q = (ranks.mean(axis=1) * n - 0.5) / n          # average rank, kept inside (0, 1)
    sig["ens_rank"] = pd.Series(norm.ppf(q.clip(1e-3, 1 - 1e-3)), aligned.index) * scale.reindex(dates).to_numpy()
    gap = label_gap(cfg["model"]["label_horizon"])
    ic = pd.concat({m: daily_ic(sig[m], y) for m in models}, axis=1).sort_index()
    trailing = ic.rolling(126, min_periods=20).mean().shift(gap)   # only realized labels
    w = trailing.clip(lower=0)
    w = w.div(w.sum(axis=1), axis=0)
    w = w.where(w.sum(axis=1) > 0, 1.0 / len(models)).fillna(1.0 / len(models))
    wd = w.reindex(dates).to_numpy()
    sig["ens_ic"] = pd.Series((aligned.to_numpy() * wd).sum(axis=1), aligned.index)
    sig["ens_trees"] = aligned[[m for m in ["rf", "lgbm"] if m in models]].mean(axis=1)

    # Rule baselines (no learning), put in the same units so they face the same hurdle
    X = fs.X.reindex(aligned.index)
    sc = scale.reindex(dates).to_numpy()
    sig["rule_momentum"] = xs_z(X["mom_12_1"]) * sc
    sig["rule_lowvol"] = -xs_z(X["vol_20"]) * sc
    sig["rule_trend"] = xs_z(X["ma50_gap"]) * sc

    # Single-family sleeves from the production model's per-family predictions
    if "lgbm" in raw:
        for f in FAMILIES:
            if f in raw["lgbm"]:
                sig[f"fam_{f}"] = raw["lgbm"][f]
    return {k: v.dropna() for k, v in sig.items()}, ic


META = {
    **{m: (lbl, "model", d) for m, (lbl, d) in MODEL_META.items()},
    "ens_mean": ("Ensemble: mean", "ensemble", "Average of the five model signals."),
    "ens_rank": ("Ensemble: rank average", "ensemble", "Average cross-sectional rank of the five models; robust to scale."),
    "ens_ic": ("Ensemble: IC-weighted", "ensemble", "Stacks models by trailing 126-day rank IC (realized labels only)."),
    "ens_trees": ("Ensemble: trees", "ensemble", "Random forest plus LightGBM."),
    "rule_momentum": ("Rule: 12-1 momentum", "rule", "Rank by 12-month return skipping the last month. No learning."),
    "rule_lowvol": ("Rule: low volatility", "rule", "Prefer the calmest ETFs. No learning."),
    "rule_trend": ("Rule: 50-day trend", "rule", "Distance above the 50-day average. No learning."),
    **{f"fam_{f}": (f"Family: {f.replace('_', ' ')}", "family", f"LightGBM using only the {f.replace('_', ' ')} family.") for f in FAMILIES},
    "naive": ("Naive sleeve", "baseline", "Inverse-volatility across every eligible ETF. No signal at all."),
    "spy": ("SPY", "standalone", "Buy and hold the S&P 500."),
    "sixty_forty": ("60/40", "standalone", "60% SPY, 40% IEF, drift with a 2% dead-band."),
}


# ---------------------------------------------------------------- sleeve simulation
def sleeve_only(targets: pd.DataFrame, cfg: dict, sleeve: list[str]) -> pd.DataFrame:
    sw = cfg["portfolio"]["sleeve_weight"]
    core = cfg["universe"]["core"]
    out = targets.copy()
    out[sleeve] = targets[sleeve] / sw
    out[core] = (1 - out[sleeve].sum(axis=1)).clip(lower=0)
    return out


def trade_stats(weights: pd.DataFrame, hr: pd.DataFrame, sleeve: list[str], periods: dict) -> dict:
    """Round trips per sleeve name: a trade is a continuous holding spell."""
    spy = hr["SPY"].reindex(weights.index).fillna(0)
    rows = []
    for t in sleeve:
        if t not in weights:
            continue
        held = weights[t].to_numpy() > 1e-9
        if not held.any():
            continue
        r = hr[t].reindex(weights.index).fillna(0).to_numpy()
        w = weights[t].to_numpy()
        start = None
        for i, h in enumerate(np.append(held, False)):
            if h and start is None:
                start = i
            elif not h and start is not None:
                seg = slice(start, i)
                rows.append({
                    "entry": weights.index[start], "days": i - start,
                    "ret": float(np.prod(1 + r[seg]) - 1),
                    "spy": float(np.prod(1 + spy.to_numpy()[seg]) - 1),
                    "pnl": float((w[seg] * r[seg]).sum()),
                })
                start = None
    trades = pd.DataFrame(rows)
    out = {}
    for name, (a, b) in periods.items():
        if trades.empty:
            out[name] = {}
            continue
        t = trades[(trades["entry"] >= a) & (trades["entry"] <= b)]
        if t.empty:
            out[name] = {}
            continue
        years = ((pd.Timestamp(b) - pd.Timestamp(a)).days or 1) / 365.25
        pos, neg = t["pnl"][t["pnl"] > 0].sum(), -t["pnl"][t["pnl"] < 0].sum()
        out[name] = {
            "trades": int(len(t)),
            "trades_per_year": float(len(t) / years),
            "win_rate": float((t["ret"] > 0).mean()),
            "beat_spy_rate": float((t["ret"] > t["spy"]).mean()),
            "avg_hold_days": float(t["days"].mean()),
            "avg_win": float(t.loc[t["ret"] > 0, "ret"].mean()) if (t["ret"] > 0).any() else None,
            "avg_loss": float(t.loc[t["ret"] <= 0, "ret"].mean()) if (t["ret"] <= 0).any() else None,
            "profit_factor": float(pos / neg) if neg > 0 else None,
        }
    return out


def signal_stats(sig: pd.Series, y: pd.Series, fwd: pd.Series, sleeve: list[str], periods: dict,
                 h: int = 5) -> tuple[dict, dict, pd.Series]:
    sig = sig[sig.index.get_level_values("ticker").isin(sleeve)]
    ic = daily_ic(sig, y)
    df = pd.concat([sig.rename("s"), y.rename("y"), fwd.rename("f")], axis=1).dropna()
    df["dec"] = df.groupby(level="date")["s"].rank(pct=True).mul(10).clip(upper=9.999).astype(int)
    stats, calib = {}, {}
    for name, (a, b) in periods.items():
        icp = ic[(ic.index >= a) & (ic.index <= b)]
        d = df[(df.index.get_level_values("date") >= a) & (df.index.get_level_values("date") <= b)]
        stats[name] = {
            "ic": float(icp.mean()) if len(icp) else None,
            "ic_t": float(icp.mean() / icp.std() * np.sqrt(len(icp) / h)) if len(icp) > 10 else None,  # /h: overlapping h-day labels
            "hit_rate": float((np.sign(d["s"]) == np.sign(d["y"])).mean()) if len(d) else None,
        }
        calib[name] = [round(float(v) * 1e4, 2) for v in d.groupby("dec")["f"].mean().reindex(range(10)).fillna(0)]
    return stats, calib, ic


# ---------------------------------------------------------------- export
def _arr(s: pd.Series, idx) -> list:
    return [round(float(v), 7) for v in s.reindex(idx).fillna(0.0).to_numpy()]


def build_lab(h: int = 5) -> None:
    global LAB, OUT, REPORT
    LAB, OUT, REPORT = lab_dir(h), out_path(h), report_dir(h)
    cfg = horizon_cfg(load_config(), h)
    panel, fs, y = load_inputs(cfg, refresh=False)
    ev = cfg["evaluation"]
    end = panel.index[-1]
    periods = {"research": (pd.Timestamp(ev["research_start"]), pd.Timestamp(ev["research_end"])),
               "holdout": (pd.Timestamp(ev["holdout_start"]), end)}
    sleeve = sleeve_universe(cfg)
    tickers = list(panel.tickers)
    hr = hold_returns(panel)
    fwd = forward_returns(panel, cfg["model"]["label_horizon"]).stack(future_stack=True)
    fwd.index.names = ["date", "ticker"]
    c = cfg["costs"]
    half = pd.Series({t: c["half_spread_bps"].get(t, c["default_half_spread_bps"]) / 1e4 for t in tickers})
    total_cost = half + c["slippage_bps"] / 1e4
    band = c["deadband"] / cfg["portfolio"]["sleeve_weight"]

    print("signals ...")
    signals, model_ic = build_signals(fs, y, cfg)
    start = periods["research"][0]

    series, static, calib, ic_year = {}, {}, {}, {}
    idx = None
    for key, sig in signals.items():
        print(" ", key)
        targets, _ = build_targets(sig, fs, cfg, sleeve)
        targets = targets.reindex(columns=tickers).fillna(0.0)
        targets = targets[targets.index >= start]
        so = sleeve_only(targets, cfg, sleeve)
        res = simulate(so, hr, total_cost, band)
        idx = res.returns.index if idx is None else idx.intersection(res.returns.index)
        traded = res.traded
        series[key] = {
            "gross": res.gross,
            "slip": traded.sum(axis=1) * c["slippage_bps"] / 1e4,
            "half": traded @ half,
        }
        st = trade_stats(res.weights, hr, sleeve, periods)
        used = res.weights[[t for t in sleeve if t in res.weights]].sum(axis=1)
        for p, (a, b) in periods.items():
            st.setdefault(p, {})["sleeve_used"] = float(used.loc[a:b].mean())
        ss, cal, ic = signal_stats(sig, y, fwd, sleeve, periods, cfg["model"]["label_horizon"])
        static[key] = {p: {**st.get(p, {}), **ss.get(p, {})} for p in periods}
        calib[key] = cal
        ic_year[key] = {str(k): round(float(v), 4) for k, v in ic.groupby(ic.index.year).mean().items()}

    # naive sleeve (no signal)
    print("  naive")
    naive_t = B.naive_sleeve(idx, tickers, fs, cfg, sleeve)
    res = simulate(sleeve_only(naive_t, cfg, sleeve), hr, total_cost, band)
    series["naive"] = {"gross": res.gross, "slip": res.traded.sum(axis=1) * c["slippage_bps"] / 1e4,
                       "half": res.traded @ half}
    static["naive"] = {p: v for p, v in trade_stats(res.weights, hr, sleeve, periods).items()}
    used = res.weights[[t for t in sleeve if t in res.weights]].sum(axis=1)
    for p, (a, b) in periods.items():
        static["naive"].setdefault(p, {})["sleeve_used"] = float(used.loc[a:b].mean())
    # standalone benchmarks
    sf = simulate(B.sixty_forty(idx, tickers), hr, total_cost, c["deadband"])
    standalone = {
        "spy": {"gross": hr["SPY"].reindex(idx), "slip": pd.Series(0.0, idx), "half": pd.Series(0.0, idx)},
        "sixty_forty": {"gross": sf.gross, "slip": sf.traded.sum(axis=1) * c["slippage_bps"] / 1e4, "half": sf.traded @ half},
    }

    data = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "periods": {k: [a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")] for k, (a, b) in periods.items()},
        "regime": [int(v) for v in fs.regime.reindex(idx).fillna(1)],
        "core_weight": cfg["portfolio"]["core_weight"],
        "base_slippage_bps": c["slippage_bps"],
        "production": "lgbm",
        "horizon": h,
        "strategies": {},
        "model_ic_corr": None,
    }
    # frozen research v2 portfolios (full portfolios, committed in reports/v2), if present
    v2 = ROOT / "reports" / "v2"
    tag = "" if h == 5 else f"_h{h}"
    if (v2 / f"lab_series{tag}.parquet").exists():
        ser = pd.read_parquet(v2 / f"lab_series{tag}.parquet")
        for key, m in json.loads((v2 / f"lab_meta{tag}.json").read_text()).items():
            META[key] = (m["label"], "firm", m["desc"])
            series[key] = {f: ser[f"{key}:{f}"].reindex(idx).fillna(0.0) for f in ("gross", "slip", "half")}
    for key, s in {**series, **standalone}.items():
        label, group, desc = META[key]
        data["strategies"][key] = {
            "label": label, "group": group, "desc": desc,
            "gross": _arr(s["gross"], idx), "slip": _arr(s["slip"], idx), "half": _arr(s["half"], idx),
            "static": static.get(key, {}), "calibration": calib.get(key), "ic_by_year": ic_year.get(key),
        }
    # Monthly factor table and the month in which each day's return is realized (open t+1 -> open t+2)
    pos = panel.index.get_indexer(idx)
    realized = panel.index[np.minimum(pos + 2, len(panel.index) - 1)].strftime("%Y-%m")
    months = sorted(set(realized))
    fac = monthly_factors(panel.close, cfg["data"]["cache_dir"]).reindex(months)
    mpos = {m: i for i, m in enumerate(months)}
    data["factor_months"] = months
    data["rmonth"] = [mpos[m] for m in realized]
    data["factors"] = {c: [None if pd.isna(v) else round(float(v), 6) for v in fac[c]] for c in [*FACTORS, "rf"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    write_report(data, cfg)
    horizon_summary()


def horizon_summary() -> None:
    """Cross-horizon table for the Lab: each strategy at 1, 5 and 21 days, 65% core, base slippage."""
    files = {str(h): out_path(h) for h in HORIZONS}
    if not all(p.exists() for p in files.values()):
        return
    D = {h: json.loads(p.read_text()) for h, p in files.items()}
    keys = [k for k in D["5"]["strategies"] if all(k in D[h]["strategies"] for h in files)]
    rows = []
    for k in keys:
        row = {"key": k, "label": D["5"]["strategies"][k]["label"]}
        for h, d in D.items():
            idx = pd.DatetimeIndex(d["dates"])
            s = d["strategies"][k]
            c = 0.0 if s["group"] == "standalone" else d["core_weight"]
            spy = pd.Series(d["strategies"]["spy"]["gross"], idx)
            net = pd.Series(s["gross"], idx) - pd.Series(s["slip"], idx) - pd.Series(s["half"], idx)
            tot = c * spy + (1 - c) * net
            cost = (1 - c) * (pd.Series(s["slip"], idx) + pd.Series(s["half"], idx))
            turn = (1 - c) * pd.Series(s["slip"], idx) / (d["base_slippage_bps"] / 1e4)
            per = {**{p: tuple(v) for p, v in d["periods"].items()}, "full": (d["periods"]["research"][0], d["dates"][-1])}
            row[h] = {}
            for p, (a, b) in per.items():
                r, bm = tot.loc[a:b], spy.loc[a:b]
                yrs = len(r) / 252
                m = summary(r, bm)
                row[h][p] = {"sharpe": m["Sharpe"], "excess": m["Excess CAGR vs SPY"],
                             "ir": m["Information ratio"] if k != "spy" else None,
                             "cost": float(cost.loc[a:b].sum() / yrs), "turnover": float(turn.loc[a:b].sum() / yrs)}
        rows.append(row)
    p = ROOT / "site" / "data" / "lab_horizons.json"
    p.write_text(json.dumps({"rows": rows}, separators=(",", ":"), default=lambda x: None))
    print(f"wrote {p}")


def monthly_alpha(daily: pd.Series, data: dict, a, b) -> dict:
    """Six-factor alpha of a daily series, aggregated to the month its returns were realized."""
    idx = pd.DatetimeIndex(data["dates"])
    mask = (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
    rm = pd.Series(data["rmonth"], idx)[mask]
    r = daily[mask]
    grp = (1 + r).groupby(rm.to_numpy())
    monthly = (grp.prod() - 1)[grp.size() >= 15]
    fac = pd.DataFrame(data["factors"]).astype(float)
    ex = monthly - fac["rf"].reindex(monthly.index)
    return factor_alpha(ex, fac[FACTORS].reindex(monthly.index))


def write_report(data: dict, cfg: dict) -> None:
    """Static markdown leaderboard at the production core weight and base costs."""
    idx = pd.DatetimeIndex(data["dates"])
    cw = data["core_weight"]
    spy = pd.Series(data["strategies"]["spy"]["gross"], idx)
    lines = [f"# Model Lab ({data['horizon']}-session horizon)", "",
             f"Generated {data['generated']}. Total portfolio = {cw:.0%} SPY + {1 - cw:.0%} sleeve, after costs, "
             "fills at the next open. Interactive version: `site/lab.html`.", "",
             "Model choices are made on the research period. Holdout columns are for information only.", "",
             "6-factor alpha: annualized intercept from regressing monthly excess returns on market, size, value, "
             "momentum (Kenneth R. French Data Library), bond term (IEF) and commodity (DBC) factors; Newey-West "
             "t-stat (3 lags) in parentheses. |t| below 2 means the alpha is not distinguishable from zero.", ""]
    for p, (a, b) in data["periods"].items():
        rows = []
        for s in data["strategies"].values():
            net = pd.Series(s["gross"], idx) - pd.Series(s["slip"], idx) - pd.Series(s["half"], idx)
            tot = net if s["group"] == "standalone" else cw * spy + (1 - cw) * net
            r = tot.loc[a:b]
            m = summary(r, spy.loc[a:b])
            st = s["static"].get(p, {}) if s["static"] else {}
            rows.append((s["label"], m, {**st, **{"fa_" + k: v for k, v in monthly_alpha(tot, data, a, b).items()}}))
        rows.sort(key=lambda x: -x[1]["Sharpe"])
        lines += [f"## {p.capitalize()} ({a} to {b})", "",
                  "| Strategy | CAGR | Excess vs SPY | Sharpe | Max DD | IR | 6-factor alpha (t) | Trade win rate | Rank IC |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, m, st in rows:
            wr = f"{st['win_rate']:.0%}" if st.get("win_rate") is not None else ""
            ic = f"{st['ic']:.3f}" if st.get("ic") is not None else ""
            ir = "" if pd.isna(m["Information ratio"]) else f"{m['Information ratio']:.2f}"
            fa = "" if pd.isna(st.get("fa_alpha")) else f"{st['fa_alpha']:+.1%} ({st['fa_t']:.1f})"
            lines.append(f"| {label} | {m['CAGR']:.1%} | {m['Excess CAGR vs SPY']:+.1%} | {m['Sharpe']:.2f} | "
                         f"{m['Max drawdown']:.1%} | {ir} | {fa} | {wr} | {ic} |")
        lines.append("")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "README.md").write_text("\n".join(lines))
