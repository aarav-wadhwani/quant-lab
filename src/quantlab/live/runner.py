"""The daily after-close loop: data, features, retrain, targets, report, paper orders, logs."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quantlab.backtest.engine import simulate
from quantlab.config import ROOT, sleeve_universe
from quantlab.data.calendar import last_completed_session
from quantlab.features.registry import hold_returns
from quantlab.live.broker_alpaca import AlpacaBroker, keys_present, plan_orders
from quantlab.model.pricing import trade_cost
from quantlab.pipeline import load_inputs, rebuild_inputs, run_model

LIVE = ROOT / "live"
DAILY = ROOT / "reports" / "daily"
LOOKBACK_SESSIONS = 320


def _upsert(path: Path, df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        df = pd.concat([old, df.astype({"date": str})])
        df = df.drop_duplicates(subset=key, keep="last")
    df = df.sort_values(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def shadow_record(panel, cfg) -> pd.DataFrame:
    """Forward-only record of the logged targets, simulated with the backtest's fill rules.

    Uses only targets written on their decision date, so it can never be back-filled.
    """
    path = LIVE / "targets.csv"
    if not path.exists():
        return pd.DataFrame()
    t = pd.read_csv(path, parse_dates=["date"])
    targets = t.pivot(index="date", columns="ticker", values="weight").fillna(0.0)
    tickers = list(panel.tickers)
    targets = targets.reindex(columns=tickers).fillna(0.0)
    hr = hold_returns(panel)
    if not hr.reindex(targets.index).notna().any(axis=1).any():
        return pd.DataFrame()
    cost = trade_cost(cfg, tickers)
    strat = simulate(targets, hr, cost, cfg["costs"]["deadband"])
    spy_t = pd.DataFrame(0.0, index=targets.index, columns=tickers)
    spy_t["SPY"] = 1.0
    spy = simulate(spy_t, hr, cost, 0.0)
    out = pd.DataFrame({
        "date": strat.returns.index.strftime("%Y-%m-%d"),
        "strategy_return": strat.returns.values,
        "spy_return": spy.returns.reindex(strat.returns.index).values,
    })
    out["strategy_index"] = 100 * (1 + out["strategy_return"]).cumprod()
    out["spy_index"] = 100 * (1 + out["spy_return"]).cumprod()
    out.to_csv(LIVE / "shadow_nav.csv", index=False)
    return out


def reconcile_fills(broker: AlpacaBroker, panel) -> None:
    """Fill price of each queued order versus that session's official open, in basis points."""
    path = LIVE / "orders.csv"
    if not path.exists():
        return
    orders = pd.read_csv(path, dtype={"date": str, "order_id": str})
    if "fill_price" not in orders:
        orders["fill_price"], orders["open_price"], orders["slippage_bps"] = None, None, None
    todo = orders[orders["fill_price"].isna() & orders["order_id"].notna() & (orders["order_id"] != "")]
    for i, row in todo.iterrows():
        price, _ = broker.order_fill(row["order_id"])
        if price is None:
            continue
        nxt = panel.index[panel.index > pd.Timestamp(row["date"])]
        if not len(nxt) or row["symbol"] not in panel.open:
            continue
        ref = float(panel.open.loc[nxt[0], row["symbol"]])
        sign = 1 if row["side"] == "buy" else -1
        orders.loc[i, ["fill_price", "open_price", "slippage_bps"]] = [price, ref, sign * (price / ref - 1) * 1e4]
    orders.to_csv(path, index=False)


def daily_report(asof, regime, target, table, conviction, weights, mode, orders) -> str:
    rows = table.sort_values("score", ascending=False)
    lines = [
        f"# Daily run {asof.date()}",
        "",
        f"Mode: **{mode}**. Regime: **{'risk-on' if regime > 0 else 'risk-off'}**. "
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}. Orders queue for the next open.",
        "",
        "## Target weights",
        "",
        "| ETF | Weight |",
        "|---|---:|",
        *[f"| {k} | {v:.1%} |" for k, v in target[target > 0].sort_values(ascending=False).items()],
        "",
        "## Scorecard (sleeve candidates)",
        "",
        "| ETF | Conviction (0-100) | Exp. return / day (bps) | Hurdle (bps) | Edge per unit risk |",
        "|---|---:|---:|---:|---:|",
        *[f"| {k} | {conviction.get(k, float('nan')):.0f} | {r.mu * 1e4:.1f} | {r.hurdle * 1e4:.1f} | {r.score:.3f} |"
          for k, r in rows.iterrows()],
        "",
        "## Family weights",
        "",
        ", ".join(f"{k} {v:.2f}" for k, v in weights.items()),
        "",
    ]
    if orders:
        lines += ["## Orders", "", "| ETF | Side | Notional | Status |", "|---|---|---:|---|",
                  *[f"| {o['symbol']} | {o['side']} | ${o['notional']:,.2f} | {o['status']} |" for o in orders], ""]
    return "\n".join(lines)


def run_daily(cfg: dict, dry_run: bool = False, require_today: bool = True,
              retries: int = 3, retry_wait: int = 600) -> dict:
    """require_today=False (a forced run) computes a report from the latest data but writes nothing
    to the forward-only logs, so the live record can never be back-filled."""
    asof = last_completed_session()
    for attempt in range(retries + 1):
        panel, fs, y = load_inputs(cfg, refresh=True, end=asof)
        if panel.index[-1] == asof or not require_today:
            break
        if attempt < retries:
            print(f"price data ends {panel.index[-1].date()}, waiting {retry_wait}s for the {asof.date()} bar")
            time.sleep(retry_wait)
    if panel.index[-1] != asof and require_today and keys_present():
        try:
            from quantlab.data.prices import append_alpaca_bar

            filled = append_alpaca_bar(panel.truncate(asof), asof)
            panel, fs, y = rebuild_inputs(filled, cfg)
            print(f"yfinance lacked {asof.date()}; used Alpaca daily bars for that session")
        except Exception as e:  # fall through to the stale-data error
            print("Alpaca bar fallback failed:", str(e)[:200])
    if panel.index[-1] != asof:
        msg = f"price data ends {panel.index[-1].date()}, expected {asof.date()}; not trading on stale data"
        if require_today:
            raise RuntimeError(msg)
        print("WARNING:", msg)
        asof = panel.index[-1]
    log = require_today
    start = panel.index[max(0, len(panel.index) - LOOKBACK_SESSIONS)]
    run = run_model(panel, fs, y, cfg, start, asof)
    target = run.targets.loc[asof]
    table = run.pricing[run.pricing["date"] == asof].set_index("ticker")
    conviction = run.wf.conviction.xs(asof, level="date")
    weights = run.wf.weights_history.loc[asof].to_dict()
    regime = int(fs.regime.loc[asof])
    ds = asof.strftime("%Y-%m-%d")

    if log:
        _upsert(LIVE / "targets.csv",
                pd.DataFrame({"date": ds, "ticker": target.index, "weight": target.values}).query("weight > 0"),
                ["date", "ticker"])
        _upsert(LIVE / "conviction.csv",
                pd.DataFrame({"date": ds, "ticker": conviction.index, "conviction": conviction.values.round(2)}),
                ["date", "ticker"])

    live = keys_present() and not dry_run and log
    mode = "paper (Alpaca)" if live else ("dry run (no orders)" if log else "forced preview (not logged)")
    submitted: list[dict] = []
    equity = None
    if live:
        broker = AlpacaBroker()
        reconcile_fills(broker, panel)
        broker.cancel_open_orders()
        equity = broker.equity()
        positions = broker.positions()
        orders = plan_orders(target, positions, equity, cfg["costs"]["deadband"])
        submitted = broker.submit(orders)
        if submitted:
            _upsert(LIVE / "orders.csv", pd.DataFrame([{"date": ds, **o} for o in submitted]), ["date", "symbol", "side"])
        _upsert(LIVE / "account_nav.csv",
                pd.DataFrame([{"date": ds, "equity": equity, "spy_close": float(panel.close.loc[asof, "SPY"])}]),
                ["date"])

    shadow = shadow_record(panel, cfg)
    if log:
        DAILY.mkdir(parents=True, exist_ok=True)
        (DAILY / f"{ds}.md").write_text(daily_report(asof, regime, target, table, conviction, weights, mode, submitted))
    latest = {
        "date": ds,
        "mode": mode,
        "regime": "risk-on" if regime > 0 else "risk-off",
        "targets": {k: round(float(v), 4) for k, v in target[target > 0].sort_values(ascending=False).items()},
        "scorecard": [
            {"ticker": k, "conviction": round(float(conviction.get(k, 50)), 1), "mu_bps": round(r.mu * 1e4, 2),
             "hurdle_bps": round(r.hurdle * 1e4, 2), "score": round(r.score, 4), "weight": round(r.weight, 4)}
            for k, r in table.sort_values("score", ascending=False).iterrows()
        ],
        "family_weights": {k: round(float(v), 3) for k, v in weights.items()},
        "equity": equity,
        "orders": submitted,
        "shadow_days": int(len(shadow)),
        "sleeve": sleeve_universe(cfg),
    }
    (LIVE / "latest.json").write_text(json.dumps(latest, indent=2))
    return latest
