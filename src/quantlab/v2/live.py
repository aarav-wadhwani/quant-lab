"""Forward paper track for the frozen v2 130/30 strategy (config/v2_paper.yaml).

Two records, both forward-only (rows are written on their decision date and never back-filled):
- shadow book: the logged target weights replayed with the backtest's fill and cost rules, from the
  first scheduled run on; needs no broker.
- paper account: a separate Alpaca paper account with whole-share orders, once ALPACA_V2_* keys exist.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quantlab.config import ROOT
from quantlab.data.calendar import last_completed_session
from quantlab.features.registry import hold_returns
from quantlab.v2.broker import WholeShareBroker, keys_present, plan_share_orders, target_shares
from quantlab.v2.data import asset_classes, load_v2_config, load_v2_inputs
from quantlab.v2.portfolio import TEOptimizer, combine, rebalance_target
from quantlab.v2.signals import BENCH, build_signals

LIVE = ROOT / "live" / "v2"


def frozen() -> dict:
    return yaml.safe_load((ROOT / "config" / "v2_paper.yaml").read_text())


def _cfg(F: dict) -> dict:
    cfg = load_v2_config()
    cfg["data"]["cache_dir"] = F["cache_dir"]
    cfg["protocol"].update({k: F[k] for k in ("beta_bounds", "long_short", "max_weight", "cov_window", "assumed_ic")})
    return cfg


def costs(cfg: dict, tickers: list[str]) -> np.ndarray:
    c = cfg["costs"]
    hs = np.array([c["half_spread_bps"].get(t, c["default_half_spread_bps"]) for t in tickers])
    return (hs + c["slippage_bps"]) / 1e4


def _upsert(path: Path, df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    if path.exists():
        df = pd.concat([pd.read_csv(path, dtype={"date": str}), df.astype({"date": str})])
        df = df.drop_duplicates(subset=key, keep="last")
    df = df.sort_values(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def replay(tw: pd.DataFrame, hr: pd.DataFrame, cost: np.ndarray, borrow_bps: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Shadow book: start in cash, trade to each logged target at the next open, drift in between."""
    tickers = list(tw.columns)
    w = np.zeros(len(tickers))
    if tw.empty:
        return pd.DataFrame(columns=["date", "strategy_return", "spy_return"]), w
    H_all = hr.reindex(columns=tickers)
    days = hr.index[(hr.index >= tw.index[0]) & hr[BENCH].notna()]
    borrow = borrow_bps / 1e4 / 252
    rows = []
    for d in days:
        c = 0.0
        if d in tw.index:
            new = tw.loc[d].to_numpy()
            c = float((np.abs(new - w) * cost).sum())
            w = new
        H = H_all.loc[d].fillna(0.0).to_numpy()
        g = float(w @ H)
        rows.append({"date": d.strftime("%Y-%m-%d"), "strategy_return": g - borrow * float(np.clip(-w, 0, None).sum()) - c,
                     "spy_return": float(hr.loc[d, BENCH])})
        w = w * (1 + H) / (1 + g) if 1 + g != 0 else w
    out = pd.DataFrame(rows)
    if len(out):
        out["strategy_index"] = 100 * (1 + out["strategy_return"]).cumprod()
        out["spy_index"] = 100 * (1 + out["spy_return"]).cumprod()
    return out, w


def stop_check(strat: pd.Series, spy: pd.Series, max_gap: float = 0.10, max_te: float = 0.09) -> dict:
    """Pre-registered stop rules on a daily return record (forward test rule 3)."""
    if len(strat) < 2:
        return {"gap_vs_spy": None, "te_63d": None, "stop": False}
    gap = float((1 + strat).prod() - (1 + spy).prod())
    te = float((strat - spy).tail(63).std() * np.sqrt(252)) if len(strat) >= 63 else None
    return {"gap_vs_spy": gap, "te_63d": te, "stop": bool(gap < -max_gap or (te is not None and te > max_te))}


def _logged_targets(tickers: list[str]) -> pd.DataFrame:
    p = LIVE / "targets.csv"
    if not p.exists():
        return pd.DataFrame(columns=tickers, index=pd.DatetimeIndex([], name="date"), dtype=float)
    t = pd.read_csv(p, parse_dates=["date"])
    return t.pivot(index="date", columns="ticker", values="weight").reindex(columns=tickers).fillna(0.0)


def _reconcile(broker: WholeShareBroker, panel) -> None:
    p = LIVE / "orders.csv"
    if not p.exists():
        return
    o = pd.read_csv(p, dtype={"date": str, "order_id": str})
    for col in ("fill_price", "open_price", "slippage_bps"):
        if col not in o:
            o[col] = np.nan
    todo = o[o["fill_price"].isna() & o["order_id"].notna() & (o["order_id"] != "")]
    for i, row in todo.iterrows():
        try:
            px = broker.order_fill(row["order_id"])
        except Exception:
            continue
        nxt = panel.index[panel.index > pd.Timestamp(row["date"])]
        if px is None or not len(nxt) or row["symbol"] not in panel.open:
            continue
        ref = float(panel.open.loc[nxt[0], row["symbol"]])
        sign = 1 if row["side"] == "buy" else -1
        o.loc[i, ["fill_price", "open_price", "slippage_bps"]] = [px, ref, sign * (px / ref - 1) * 1e4]
    o.to_csv(p, index=False)


def run(dry_run: bool = False, require_today: bool = True, retries: int = 2, retry_wait: int = 600) -> dict:
    F = frozen()
    cfg = _cfg(F)
    P = cfg["protocol"]
    tickers = F["tickers"]
    asof = last_completed_session()
    for attempt in range(retries + 1):
        inp = load_v2_inputs(cfg, tickers, refresh=True)
        if inp.panel.index[-1] == asof or not require_today:
            break
        if attempt < retries:
            print(f"price data ends {inp.panel.index[-1].date()}, waiting {retry_wait}s for {asof.date()}")
            time.sleep(retry_wait)
    panel = inp.panel
    if panel.index[-1] != asof:
        msg = f"price data ends {panel.index[-1].date()}, expected {asof.date()}; not trading on stale data"
        if require_today:
            raise RuntimeError(msg)
        print("WARNING:", msg)
        asof = panel.index[-1]
    log = require_today
    ds = asof.strftime("%Y-%m-%d")
    S = build_signals(inp, tickers, asset_classes(cfg))
    score = combine(S, None, F["combiner"], pd.DatetimeIndex([asof])).loc[asof]
    hr = hold_returns(panel)
    cost = costs(cfg, tickers)
    tw = _logged_targets(tickers)
    tw = tw[tw.index < asof]                                   # a same-day rerun recomputes, never stacks
    last = tw.index.max() if len(tw) else None
    since = int(((panel.index > last) & (panel.index <= asof)).sum()) if last is not None else None
    rebalance = last is None or since >= F["rebalance_every"]

    live = keys_present() and not dry_run and log
    mode = "paper account (Alpaca, whole shares)" if live else ("shadow book only" if log else "forced preview (not logged)")
    broker, acct, qty, mv, shortable = None, None, {}, {}, None
    if live:
        broker = WholeShareBroker()
        _reconcile(broker, panel)
        broker.cancel_open_orders()
        acct = broker.account()
        qty, mv = broker.positions()
        sh = broker.shortable([t for t in tickers if t != BENCH])
        shortable = np.array([sh.get(t, False) for t in tickers])
        w0 = np.array([mv.get(t, 0.0) / acct["equity"] for t in tickers])
    else:
        _, w0 = replay(tw, hr, cost, F["long_short"]["borrow_bps"])

    if rebalance:
        opt = TEOptimizer(tickers, F["te_budget"], P["max_weight"], P["beta_bounds"], long_short=P["long_short"])
        rets = np.log(panel.close[tickers]).diff()
        new = rebalance_target(opt, asof, score, S, rets, panel.index.get_loc(asof), P, tickers, cost, w0, shortable)
        target = pd.Series(new, tickers)
    else:
        target = tw.loc[last]
    prices = panel.close.loc[asof, tickers]
    if log and rebalance:
        rows = pd.DataFrame({"date": ds, "ticker": tickers, "weight": target.round(6).values,
                             "price": prices.round(4).values, "mode": mode})
        _upsert(LIVE / "targets.csv", rows[rows["weight"] != 0], ["date", "ticker"])

    submitted: list[dict] = []
    if live:
        tq = target_shares(target, prices, acct["equity"])
        orders = plan_share_orders(tq, qty, prices, acct["equity"], rebalance, F["min_trade_frac"])
        submitted = broker.submit(orders)
        if submitted:
            _upsert(LIVE / "orders.csv", pd.DataFrame([{"date": ds, **o} for o in submitted]), ["date", "symbol", "leg"])
        _upsert(LIVE / "nav.csv", pd.DataFrame([{"date": ds, "equity": acct["equity"], "long_mv": acct["long_mv"],
                                                 "short_mv": acct["short_mv"], "spy_close": float(prices[BENCH])}]),
                ["date"])

    shadow = pd.DataFrame()
    if log:
        shadow, _ = replay(_logged_targets(tickers), hr, cost, F["long_short"]["borrow_bps"])
        if len(shadow):
            shadow.to_csv(LIVE / "shadow_nav.csv", index=False)
    record = None
    if (LIVE / "nav.csv").exists():
        nav = pd.read_csv(LIVE / "nav.csv")
        if len(nav) >= 2:
            record = ("paper account", nav["equity"].pct_change().dropna(), nav["spy_close"].pct_change().dropna())
    if record is None and len(shadow):
        record = ("shadow book", shadow["strategy_return"], shadow["spy_return"])
    stops = {"record": record[0], **stop_check(record[1].reset_index(drop=True), record[2].reset_index(drop=True))} if record else None
    beta = S["_beta"].reindex(columns=tickers).loc[asof].fillna(0).copy()
    beta[BENCH] = 1.0
    latest = {
        "date": ds, "mode": mode, "strategy": F["name"], "frozen_trial": F["frozen_trial"],
        "rebalanced": bool(rebalance),
        "next_rebalance_in": int(F["rebalance_every"] - (0 if rebalance else since)),
        "targets": {k: round(float(v), 4) for k, v in target[target != 0].sort_values(ascending=False).items()},
        "gross_long": round(float(target.clip(lower=0).sum()), 4),
        "gross_short": round(float(-target.clip(upper=0).sum()), 4),
        "beta": round(float(target @ beta), 3),
        "not_shortable": [t for t, ok in zip(tickers, shortable, strict=True) if not ok and t != BENCH] if shortable is not None else None,
        "account": acct, "orders": submitted, "stop_rules": stops,
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }
    if log:
        (LIVE / "latest.json").write_text(json.dumps(latest, indent=2, default=float))
    return latest
