"""Build site/data/insights.json: the counterintuitive findings, recomputed from committed results only.

Reads site/data/lab*.json and reports/** (never data/raw*), so CI and the weekly Lab workflow can
regenerate it. Every number quoted in the page copy is computed here, so text and data cannot drift.

    python scripts/insights.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
V2 = REP / "v2"
OUT = ROOT / "site" / "data" / "insights.json"
A = 252


def pct(v: float, d: int = 1, sign: bool = False) -> str:
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


class Lab:
    """Total-portfolio daily returns at the production core weight, from a lab*.json file."""

    def __init__(self, path: Path):
        self.d = json.loads(path.read_text())
        self.idx = pd.DatetimeIndex(self.d["dates"])
        self.S = self.d["strategies"]
        self.c = self.d["core_weight"]
        self.spy = self._s("spy", "gross")
        self.periods = {k: tuple(v) for k, v in self.d["periods"].items()}

    def _s(self, k, f):
        return pd.Series(self.S[k][f], self.idx, dtype=float)

    def sleeve(self, k, part="net"):
        g = self._s(k, "gross")
        cost = self._s(k, "slip") + self._s(k, "half")
        return {"gross": g, "net": g - cost, "cost": cost}[part]

    def total(self, k, part="net"):
        s = self.sleeve(k, part)
        return s if self.S[k]["group"] == "standalone" else self.c * self.spy + (1 - self.c) * s

    def cut(self, s, p):
        a, b = self.periods[p]
        return s.loc[a:b]

    def sharpe(self, k, p):
        r = self.cut(self.total(k), p)
        return float(r.mean() / r.std() * np.sqrt(A))

    def excess(self, k, p, part="net"):
        return float(self.cut(self.total(k, part) - self.spy, p).mean() * A)

    def cagr_excess(self, k, p):
        r, b = self.cut(self.total(k), p), self.cut(self.spy, p)
        yrs = len(r) / A
        return float((1 + r).prod() ** (1 / yrs) - (1 + b).prod() ** (1 / yrs))

    def label(self, k):
        return self.S[k]["label"]


def build() -> dict:
    L = Lab(ROOT / "site" / "data" / "lab.json")
    prod = L.d["production"]
    st = L.S[prod]["static"]
    out: list[dict] = []

    # 1. Win rate is mostly the market
    r, h = st["research"], st["holdout"]
    assert r["win_rate"] > 0.55 and r["beat_spy_rate"] < 0.55, "win-rate insight no longer holds"
    out.append({
        "id": "win-rate",
        "title": f"Winning {pct(r['win_rate'], 0)} of trades is not skill",
        "claim": f"The production model's trades made money {pct(r['win_rate'], 0)} of the time, but beat SPY over the same days only {pct(r['beat_spy_rate'], 0)} of the time.",
        "body": ("A long-only sleeve rides the market, and the market rises on most stretches. "
                 f"The profit factor of {r['profit_factor']:.2f} looks strong for the same reason. Measured against what SPY did while each "
                 f"position was held, the model is a coin flip. In the holdout the beat-SPY rate fell to {pct(h['beat_spy_rate'], 0)}. "
                 "This is why every number on the Lab is shown relative to SPY."),
        "period": "Research 2010 to mid-2023; holdout from July 2023",
        "source": "site/data/lab.json (LightGBM trade stats)",
        "chart": {"type": "bars", "unit": "rate", "ref": 0.5, "refLabel": "coin flip",
                  "rows": [{"label": "Trades that made money (research)", "v": r["win_rate"]},
                           {"label": "Trades that beat SPY (research)", "v": r["beat_spy_rate"]},
                           {"label": "Trades that made money (holdout)", "v": h["win_rate"]},
                           {"label": "Trades that beat SPY (holdout)", "v": h["beat_spy_rate"]}]},
    })

    # 2. Decompose the shortfall: owning non-SPY assets at all, the signal's edge over naive, then costs
    def parts(k, p):
        return {"edge": L.excess(k, p, "gross") - L.excess("naive", p, "gross"), "cost": L.excess(k, p) - L.excess(k, p, "gross")}
    naive_lag = {p: L.excess("naive", p, "gross") for p in ("research", "holdout")}
    pr, ph = parts(prod, "research"), parts(prod, "holdout")
    assert naive_lag["research"] < 0 and pr["edge"] > 0 and -pr["cost"] > 0.5 * pr["edge"], "decomposition insight no longer holds"
    keys = [prod, "ridge", "ens_mean", "rule_momentum", "rule_lowvol", "v2_13030"]
    out.append({
        "id": "not-costs",
        "title": "Most of the gap to SPY comes from not owning SPY, and costs eat most of the model's edge",
        "claim": (f"A sleeve with no signal at all trailed SPY by {pct(-naive_lag['research'], 2)} a year before costs. The production model beat that "
                  f"no-signal sleeve by {pct(pr['edge'], 2)} a year before costs, and then paid {pct(-pr['cost'], 2)} in trading costs."),
        "body": ("Three things separate the strategy from SPY. First, diversifying into bonds, commodities and sectors cost return over a period "
                 "when US large caps led almost everything; the naive sleeve shows that drag with no forecasting involved. Second, the model's "
                 "signal added a little on top of the naive sleeve. Third, trading on that signal cost nearly as much as it earned. On the holdout "
                 f"the edge before costs shrank to {pct(ph['edge'], 2, True)} and costs were {pct(-ph['cost'], 2)}, leaving the model behind the "
                 "naive sleeve. The slower, cheaper strategies (the 21-day rebuilds and the v2 portfolios) keep more of their edge. Figures are "
                 "arithmetic annual excess return of the 65% SPY plus 35% sleeve portfolio."),
        "period": "Research 2010 to mid-2023 (holdout from July 2023 noted)",
        "source": "site/data/lab.json (gross and cost series)",
        "chart": {"type": "grouped", "unit": "pct", "series": [["edge", "Edge over the naive sleeve, before costs"], ["cost", "Trading costs"]],
                  "rows": [{"label": L.label(k), **parts(k, "research")} for k in keys if k in L.S]},
    })

    # 3. Simple averaging beat machine learning
    fr = []
    for f, arm in (("trials.csv", "original"), ("trials_A.csv", "A"), ("trials_B.csv", "B")):
        d = pd.read_csv(V2 / f)
        d["arm"] = arm
        fr.append(d)
    T = pd.concat(fr)
    wins = {}
    for per in ("dev_ir", "validation_ir", "holdout_seen_ir"):
        w = n = 0
        for _, g in T.groupby(["arm", "universe", "te_budget"]):
            g = g.set_index("combiner")
            for ml in ("ridge", "lgbm"):
                n += 1
                w += int(g.loc["equal", per] > g.loc[ml, per])
        wins[per] = (w, n)
    assert all(w > 0.75 * n for w, n in wins.values()), "equal-vs-ML insight no longer holds"
    comb = T.groupby("combiner")[["dev_ir", "validation_ir", "holdout_seen_ir", "dev_turnover"]].mean()
    names = {"equal": "Equal weight", "ic_weighted": "IC-weighted", "category": "Category average", "ridge": "Ridge (ML)", "lgbm": "LightGBM (ML)"}
    out.append({
        "id": "equal-beats-ml",
        "title": "Averaging 18 signals beat machine learning on them",
        "claim": (f"Giving every signal the same weight beat both ML combiners in {wins['dev_ir'][0]} of {wins['dev_ir'][1]} like-for-like comparisons "
                  f"in development, {wins['validation_ir'][0]} of {wins['validation_ir'][1]} in validation and {wins['holdout_seen_ir'][0]} of "
                  f"{wins['holdout_seen_ir'][1]} on the holdout."),
        "body": ("When the signal is weak relative to noise, a flexible model fits the noise and reshuffles its weights every refit. "
                 f" LightGBM turned the portfolio over {comb.loc['lgbm', 'dev_turnover']:.1f} times a year against "
                 f"{comb.loc['equal', 'dev_turnover']:.1f} for equal weight. Each comparison holds the arm, universe and risk budget fixed and "
                 "changes only the combiner. It echoes the well-known result that equal (1/N) weights are hard to beat out of sample (DeMiguel, Garlappi and Uppal, 2009)."),
        "period": "Development 2010 to 2017; validation 2018 to mid-2023; holdout from July 2023 (already seen, information only)",
        "source": "reports/v2/trials.csv, trials_A.csv, trials_B.csv (5-day horizon, 60 trials)",
        "chart": {"type": "grouped", "unit": "num", "series": [["dev", "Development"], ["val", "Validation"], ["hold", "Holdout"]],
                  "yLabel": "Mean information ratio",
                  "rows": [{"label": names[c], "dev": float(comb.loc[c, "dev_ir"]), "val": float(comb.loc[c, "validation_ir"]),
                            "hold": float(comb.loc[c, "holdout_seen_ir"])} for c in ("equal", "ic_weighted", "category", "ridge", "lgbm")]},
    })

    # 4. Research rank does not predict holdout rank
    ks = [k for k in L.S if L.S[k]["group"] not in ("standalone",)]
    pts = [{"label": L.label(k), "x": L.excess(k, "research"), "y": L.excess(k, "holdout"), "group": L.S[k]["group"]} for k in ks]
    rho_x = spearmanr([p["x"] for p in pts], [p["y"] for p in pts])
    rho_s = spearmanr([L.sharpe(k, "research") for k in ks], [L.sharpe(k, "holdout") for k in ks])
    best = max(pts, key=lambda p: p["x"])
    assert abs(rho_x.statistic) < 0.4 and abs(rho_s.statistic) < 0.4, "rank-decay insight no longer holds"
    out.append({
        "id": "rank-decay",
        "title": "The research leaderboard barely predicts the holdout leaderboard",
        "claim": (f"Across {len(pts)} sleeve strategies, the rank correlation between research and holdout excess return is {rho_x.statistic:.2f} "
                  f"(p = {rho_x.pvalue:.2f}). For Sharpe ratio it is {rho_s.statistic:.2f}."),
        "body": ("If research results carried real information about the future, the points would line up along a rising diagonal. "
                 f"They scatter. The research leader, {best['label']}, went from {pct(best['x'], 2, True)} to {pct(best['y'], 2, True)} a year. "
                 "This is exactly the trap the Lab's Optimize on research button demonstrates, and the reason production choices were frozen "
                 "before the holdout was run. Note that the research v2 portfolios were themselves selected using this research window."),
        "period": "Research 2010 to mid-2023 versus holdout from July 2023",
        "source": "site/data/lab.json",
        "chart": {"type": "scatter", "unit": "pct", "xLabel": "Research excess vs SPY, per year", "yLabel": "Holdout excess vs SPY, per year", "points": pts},
    })

    # 5. Which signals work: low risk yes, reversal and value no
    sd = pd.read_csv(V2 / "signal_diagnostics_dev.csv").sort_values("IC_5d")
    top = sd.iloc[-1]
    rev = sd.set_index("signal").loc["resid_rev_5"]
    assert top["signal"] == "low_vol" and rev["IC_5d"] < 0.01, "signal-ic insight no longer holds"
    out.append({
        "id": "signal-ic",
        "title": "Calm beats exciting; short-term reversal does nothing",
        "claim": (f"The strongest of 18 signals was simply owning low-volatility ETFs (5-day rank IC {top['IC_5d']:.3f}, t = {top['t_5d']:.1f}). "
                  f"Five-day reversal, a classic statistical-arbitrage signal in single stocks, had an IC of {rev['IC_5d']:.3f}."),
        "body": ("Low volatility, betting against beta and avoiding lottery-like assets all point the same way: calmer ETFs earned more per unit "
                 "of risk than their market exposure implied. Reversal profits in single stocks are usually attributed to supplying liquidity across thousands of names; "
                 "broad ETFs are too diversified and too liquid for it to show up at a weekly horizon. Value (5-year reversal) and carry were "
                 "negative over the development window. Rank IC is the daily correlation between a signal's ranking and the next 5 days' "
                 "residual returns (return minus beta times SPY)."),
        "period": "Development 2010 to 2017",
        "source": "reports/v2/signal_diagnostics_dev.csv",
        "chart": {"type": "bars", "unit": "num3", "diverging": True,
                  "rows": [{"label": f"{s} ({c.replace('_', ' ')})", "v": float(v)} for s, c, v in zip(sd["signal"], sd["category"], sd["IC_5d"], strict=True)][::-1]},
    })

    # 6. Slow signals: IC grows with horizon
    pick = ["low_vol", "lottery", "resid_mom_12_1", "tsmom_12m", "resid_rev_5"]
    hz = json.loads((ROOT / "site" / "data" / "lab_horizons.json").read_text())["rows"]
    hz = [r for r in hz if r["key"] not in ("spy", "sixty_forty", "naive")]
    n21 = sum(max(("1", "5", "21"), key=lambda h: r[h]["research"]["sharpe"]) == "21" for r in hz)
    to_ratio = float(np.median([r["21"]["research"]["turnover"] / r["5"]["research"]["turnover"] for r in hz if r["5"]["research"]["turnover"] > 0.5]))
    sdi = sd.set_index("signal")
    lv = sdi.loc["low_vol"]
    sqrt_bench = lv["IC_1d"] * np.sqrt(21)
    assert lv["t_21d"] < lv["t_5d"] and lv["IC_21d"] <= 1.2 * sqrt_bench and n21 > len(hz) / 2, "ic-horizon insight no longer holds"
    out.append({
        "id": "ic-horizon",
        "title": "Longer horizons won by trading less, not by forecasting better",
        "claim": (f"The 21-day rebuilds had the best Sharpe ratio for {n21} of {len(hz)} Lab strategies on research data, with median turnover "
                  f"{to_ratio:.2f} times the 5-day level. The signals themselves did not get more reliable."),
        "body": (f"Low volatility's rank IC rises from {lv['IC_1d']:.3f} at 1 day to {lv['IC_5d']:.3f} at 5 days and {lv['IC_21d']:.3f} at 21 days. "
                 f"That looks like a signal getting smarter, but it is roughly what any persistent signal does: summing 21 days of a 1-day edge "
                 f"predicts about {sqrt_bench:.3f} (the 1-day IC times the square root of 21). Meanwhile the evidence weakens, because 21-day "
                 f"windows overlap and there are fewer independent ones: the t-statistic falls from {lv['t_5d']:.1f} at 5 days to {lv['t_21d']:.1f} "
                 "at 21 days. The gain from a longer horizon is cost, not foresight: the same slow information, traded less often."),
        "period": "Development 2010 to 2017 (IC); research 2010 to mid-2023 (horizon comparison)",
        "source": "reports/v2/signal_diagnostics_dev.csv; site/data/lab_horizons.json",
        "chart": {"type": "grouped", "unit": "num3", "series": [["h1", "1 day"], ["h5", "5 days"], ["h21", "21 days"]], "yLabel": "Rank IC",
                  "rows": [{"label": s_, "h1": float(sdi.loc[s_, "IC_1d"]), "h5": float(sdi.loc[s_, "IC_5d"]), "h21": float(sdi.loc[s_, "IC_21d"])} for s_ in pick]},
    })

    # 7. Risk-off days
    reg = pd.Series(L.d["regime"], L.idx)
    rr = []
    for p in ("research", "holdout"):
        s, g = L.cut(L.spy, p), L.cut(reg, p)
        for v, nm in ((1, "Risk-on"), (-1, "Risk-off")):
            x = s[g == v]
            rr.append({"label": f"{nm}, {p}", "days": int(len(x)), "ret": float(x.mean() * A), "vol": float(x.std() * np.sqrt(A)),
                       "sharpe": float(x.mean() / x.std() * np.sqrt(A))})
    on, off = rr[0], rr[1]
    s, g = L.cut(L.spy, "research"), L.cut(reg, "research")
    a, b = s[g == -1], s[g == 1]
    t = (a.mean() - b.mean()) / np.sqrt(a.var() / (len(a) / 5) + b.var() / (len(b) / 5))
    assert off["ret"] >= on["ret"] and abs(off["sharpe"] - on["sharpe"]) < 0.25 and off["vol"] > on["vol"], "risk-off insight no longer holds"
    out.append({
        "id": "risk-off",
        "title": "The risk-off alarm did not mark bad times to own stocks",
        "claim": (f"On the {off['days']} research days the regime filter flagged risk-off, SPY's following returns ran at {pct(off['ret'], 0)} a year, "
                  f"against {pct(on['ret'], 0)} on risk-on days, with {off['vol'] / on['vol']:.1f} times the volatility."),
        "body": ("The filter fires when two of three stress signs agree: SPY below its 200-day average, VIX more than one standard deviation above "
                 "normal, and credit spreads widening. Those conditions tend to arrive after a fall, when expected returns are high. "
                 f"The return gap is not statistically significant (t about {t:.1f}), so the honest reading is narrower: the alarm predicts "
                 "volatility, not lower returns. Sharpe ratios in the two states were close. Strategies that de-risk on this signal give up "
                 "return for calm, which is a choice, not an edge. Returns are measured from the next open, after the signal is known."),
        "period": "Research 2010 to mid-2023 and holdout from July 2023",
        "source": "site/data/lab.json (regime and SPY series)",
        "chart": {"type": "grouped", "unit": "pct", "series": [["ret", "Annualized return"], ["vol", "Annualized volatility"]],
                  "rows": [{"label": x["label"] + f" ({x['days']} days)", "ret": x["ret"], "vol": x["vol"]} for x in rr]},
    })

    # 8. Pre-registered pick: selection picked noise; the plain portfolio's alpha was hidden by beta
    v1 = json.loads((V2 / "verdict.json").read_text())
    t0 = pd.read_csv(V2 / "trials.csv").set_index("trial")
    sel, eq = t0.loc[v1["selected"]], t0.loc["base|equal|te6"]

    def split(row, p):
        drag = (row[f"{p}_beta"] - 1) * v1["spy"][p]["cagr"]
        return float(row[f"{p}_excess"] - drag), float(drag)

    n_neg = int((t0["dev_ir"] < 0).sum())
    e_dev, e_val = split(eq, "dev"), split(eq, "validation")
    s_val = split(sel, "validation")
    assert e_dev[0] > 0 and e_val[0] > 0 and e_dev[1] < 0 and e_val[1] < 0 and s_val[0] < 0, "beta-drag insight no longer holds"
    out.append({
        "id": "beta-drag",
        "title": "The first research run failed twice: a noisy pick, and alpha hidden by beta",
        "claim": (f"{n_neg} of 20 pre-registered trials had a negative development information ratio, so the rule picked the least bad one "
                  f"({v1['selected']}, IR {sel['dev_ir']:.2f}). Its residual return in validation was {pct(s_val[0], 1, True)} a year."),
        "body": ("The simpler equal-weight portfolio tells a different story. Its return after removing market exposure was positive in both "
                 f"periods ({pct(e_dev[0], 1, True)} in development, {pct(e_val[0], 1, True)} in validation), but leaning toward calm ETFs left "
                 f"its beta near {eq['dev_beta']:.2f}, and in a rising market that cost {pct(e_dev[1], 1, True)} and {pct(e_val[1], 1, True)} a year. "
                 "The fix was structural, not a better model: Amendment 2 held beta between 0.98 and 1.02 and allowed a 130/30 version. "
                 f"The probability of backtest overfitting for the original 20 trials was {v1['pbo']['pbo']:.2f}. Residual return here is "
                 "excess return over SPY minus (beta minus 1) times SPY's return."),
        "period": "Development 2010 to 2017; validation 2018 to mid-2023",
        "source": "reports/v2/trials.csv; reports/v2/verdict.json",
        "chart": {"type": "grouped", "unit": "pct", "series": [["res", "Residual return (signal)"], ["drag", "Beta drag"]],
                  "rows": [{"label": "Equal weight, development", "res": e_dev[0], "drag": e_dev[1]},
                           {"label": "Equal weight, validation", "res": e_val[0], "drag": e_val[1]},
                           {"label": "Pre-registered pick, validation", "res": s_val[0], "drag": s_val[1]}]},
    })

    # 9. Strategies that barely trade
    used = {k: L.S[k]["static"]["research"].get("sleeve_used") for k in L.S if L.S[k]["group"] in ("model", "ensemble", "rule")}
    lazy = sorted([k for k, v in used.items() if v is not None], key=lambda k: used[k])
    assert used[lazy[1]] < 0.10 and used[prod] > 0.5, "sleeve-used insight no longer holds"
    out.append({
        "id": "lazy-winners",
        "title": "Two strategies that look safe are mostly SPY in disguise",
        "claim": (f"{L.label(lazy[0])} and {L.label(lazy[1])} invest only {pct(used[lazy[0]], 0)} and {pct(used[lazy[1]], 0)} of the sleeve on average; "
                  f"the production model invests {pct(used[prod], 0)}."),
        "body": ("Their signals rarely clear the risk-based hurdle, so the sleeve falls back to SPY. That keeps them close to the benchmark, "
                 "with small tracking error and drawdowns much like SPY's. A strategy that rarely acts cannot lose much to SPY, but it is "
                 "not demonstrating skill either. The Lab's Sleeve used tile exists to catch this."),
        "period": "Research 2010 to mid-2023",
        "source": "site/data/lab.json (sleeve_used)",
        "chart": {"type": "bars", "unit": "pct0", "rows": [{"label": L.label(k), "v": float(used[k])} for k in lazy]},
    })

    # 10. 60/40
    sf = {p: (L.sharpe("sixty_forty", p), L.cagr_excess("sixty_forty", p)) for p in ("research", "holdout")}
    spy_sh = {p: L.sharpe("spy", p) for p in ("research", "holdout")}
    allk = [k for k in L.S if k != "spy"]
    assert max(allk, key=lambda k: L.sharpe(k, "research")) == "sixty_forty", "60/40 is no longer the top research Sharpe"
    assert min(allk, key=lambda k: L.cagr_excess(k, "research")) == "sixty_forty", "60/40 no longer has the worst research excess"
    out.append({
        "id": "sixty-forty",
        "title": "The highest Sharpe ratio on the board loses the most to SPY",
        "claim": (f"60% SPY and 40% bonds had a research Sharpe of {sf['research'][0]:.2f}, above SPY's {spy_sh['research']:.2f}, "
                  f"while trailing SPY by {pct(-sf['research'][1], 1)} a year."),
        "body": ("Sharpe ratio rewards smoothness, and bonds are smooth. The project's goal, beating the S&P 500, is a return target, so a "
                 "higher Sharpe can mean a worse result. This is why the leaderboard's headline is excess return and information ratio versus SPY, "
                 "and why the paper tracks keep beta near 1: a lower-risk portfolio only wins on return if it is levered back up."),
        "period": "Research 2010 to mid-2023",
        "source": "site/data/lab.json",
        "chart": None,
    })

    # 11. Row order alone moved the production model's result
    at = json.loads((REP / "corrections" / "attribution.json").read_text())
    rp, rc = at["research"]["Strategy"]["published"], at["research"]["Strategy"]["current_code_old_engine"]
    hp, hc = at["holdout"]["Strategy"]["published"], at["holdout"]["Strategy"]["current_code_old_engine"]
    nr = at["research"]["Naive sleeve"]
    d_r = rc["Excess CAGR vs SPY"] - rp["Excess CAGR vs SPY"]
    d_h = hc["Excess CAGR vs SPY"] - hp["Excess CAGR vs SPY"]
    assert abs(nr["published"]["Sharpe"] - nr["current_code_old_engine"]["Sharpe"]) < 1e-9, "data no longer identical"
    assert abs(d_r) > 0.002, "row-order effect no longer material"
    pub = {p: json.loads((REP / "corrections" / f"published_{p}.json").read_text())["stats"]["Strategy"]["Sharpe"] for p in ("research", "research-ridge")}
    lg_pub, rd_pub = pub["research"], pub["research-ridge"]
    lg_now = json.loads((REP / "research" / "summary.json").read_text())["stats"]["Strategy"]["Sharpe"]
    rd_now = json.loads((REP / "research-ridge" / "summary.json").read_text())["stats"]["Strategy"]["Sharpe"]
    out.append({
        "id": "row-order",
        "title": "Shuffling the training rows moved the result as much as a real design change",
        "claim": (f"Same model, same data, same settings: after a fix that only changed the order of ETFs in memory, the production model's "
                  f"research excess return over SPY moved from {pct(rp['Excess CAGR vs SPY'], 2, True)} to {pct(rc['Excess CAGR vs SPY'], 2, True)} "
                  f"a year, and its holdout figure by {pct(d_h, 1, True)}."),
        "body": ("LightGBM trains each tree on a random 80% of rows. The random draw is fixed by a seed, but which rows it picks depends on "
                 "their order, so reordering the ETFs is equivalent to a different seed. The naive sleeve, which uses no model, matched to every "
                 "digit, and ridge regression, which has no randomness, matched to twelve decimal places; only the randomized model moved. "
                 "The practical lesson: a single backtest of a randomized model is one draw from a distribution, and differences of this size "
                 "between two strategies can be noise. A fair comparison would average several seeds. The original choice of LightGBM over ridge "
                 f"rested on a research Sharpe of {lg_pub:.2f} against {rd_pub:.2f}; after Correction 1 and the new row order it is {lg_now:.2f} "
                 f"against {rd_now:.2f}, with ridge slightly ahead on excess return. (The holdout comparison also includes one fewer trading day; "
                 "the research comparison is on identical data.)"),
        "period": "Research 2010 to mid-2023 (identical data); holdout from July 2023",
        "source": "reports/corrections/attribution.json",
        "chart": {"type": "bars", "unit": "pct", "diverging": True,
                  "rows": [{"label": "Research, original row order", "v": rp["Excess CAGR vs SPY"]},
                           {"label": "Research, new row order", "v": rc["Excess CAGR vs SPY"]},
                           {"label": "Holdout, original row order", "v": hp["Excess CAGR vs SPY"]},
                           {"label": "Holdout, new row order", "v": hc["Excess CAGR vs SPY"]}]},
    })

    # 12. 18 signals, ~7 bets; and the breadth puzzle
    c = pd.read_csv(V2 / "signal_correlation_dev.csv", index_col=0).to_numpy()
    ev = np.linalg.eigvalsh(c)
    bb = {}
    for per in ("dev_ir", "validation_ir", "holdout_seen_ir"):
        w = n = 0
        for _, g in T.groupby(["arm", "combiner", "te_budget"]):
            g = g.set_index("universe")
            n += 1
            w += int(g.loc["base", per] > g.loc["broad", per])
        bb[per] = (w, n)
    out.append({
        "id": "breadth",
        "title": "Eighteen signals are really about seven, and more ETFs made results worse",
        "claim": (f"The correlation structure of the 18 signals implies {ev.sum() ** 2 / (ev ** 2).sum():.1f} independent bets; the largest "
                  f"common factor alone explains {pct(ev.max() / ev.sum(), 0)} of their variation."),
        "body": ("Momentum over 3, 12 and 12-minus-1 months, trend and 52-week highs largely say the same thing, and so do the four low-risk signals. "
                 "Grinold's fundamental law says skill scales with the square root of independent bets, so adding a sixth momentum variant adds "
                 "almost nothing. The same law predicts that more assets should help, and here it did not: adding 30 ETFs raised the effective "
                 "number of independent assets from 9.7 to 12.8 (docs/research/firm-methods.md), yet the original universe beat the broad one in "
                 f"{bb['dev_ir'][0]} of {bb['dev_ir'][1]} like-for-like trials in development and {bb['validation_ir'][0]} of {bb['validation_ir'][1]} "
                 f"in validation (only {bb['holdout_seen_ir'][0]} of {bb['holdout_seen_ir'][1]} on the holdout). The law assumes the signal is "
                 "equally good on every asset; a likely reading is that these signals were weaker, or costlier to trade, on the added funds."),
        "period": "Development 2010 to 2017; validation 2018 to mid-2023; holdout noted",
        "source": "reports/v2/signal_correlation_dev.csv; reports/v2/trials*.csv; docs/research/firm-methods.md",
        "chart": None,
    })

    # 13. Overfitting control
    v2 = json.loads((V2 / "verdict_amend2.json").read_text())
    v3 = json.loads((V2 / "verdict_amend3.json").read_text())
    assert v1["pbo"]["pbo"] > v2["pbo_all_60"]["pbo"] > v3["pbo_all"]["pbo"], "PBO path no longer falls"
    out.append({
        "id": "pbo",
        "title": "Testing more strategies made the overfitting score better, not worse",
        "claim": (f"The probability of backtest overfitting fell from {v1['pbo']['pbo']:.2f} (20 trials) to {v2['pbo_all_60']['pbo']:.2f} (60) "
                  f"and {v3['pbo_all']['pbo']:.2f} (140)."),
        "body": ("PBO asks: if you pick the best trial on one half of the history, how often does it land in the bottom half on the other? "
                 "It falls when the trial set contains strategies that are consistently good, not when there are fewer trials. The later "
                 "amendments added trials that share a real, persistent structure (beta held at 1), so the best ones stayed good out of sample. "
                 "The deflated Sharpe ratio moves the other way: it charges for every extra trial, which is why the chosen portfolio's "
                 f"development DSR was only {v2['dsr_dev_n60']:.2f}. One caveat weakens the good news: Amendment 2 was designed after the "
                 "validation results had been seen, and validation is inside the sample PBO splits, so the lower score is not clean evidence."),
        "period": "2010 to mid-2023 (CSCV with 16 blocks)",
        "source": "reports/v2/verdict.json, verdict_amend2.json, verdict_amend3.json",
        "chart": {"type": "bars", "unit": "num", "ref": 0.5, "refLabel": "coin flip",
                  "rows": [{"label": "Pre-registered (20 trials)", "v": v1["pbo"]["pbo"]}, {"label": "Amendment 2 (60 trials)", "v": v2["pbo_all_60"]["pbo"]},
                           {"label": "Amendment 3 (140 trials)", "v": v3["pbo_all"]["pbo"]}]},
    })

    live_rows = 0
    for f in ("live/targets.csv", "live/v2/targets.csv"):
        p = ROOT / f
        if p.exists():
            live_rows += max(0, len(p.read_text().strip().splitlines()) - 1)
    return {"generated": date.today().isoformat(), "live_rows": live_rows, "insights": out}


def main() -> None:
    data = build()
    OUT.write_text(json.dumps(data, indent=1, default=float))
    print(f"wrote {OUT} ({len(data['insights'])} insights)")


if __name__ == "__main__":
    main()
