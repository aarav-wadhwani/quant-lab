"""Whole-share Alpaca paper broker for the v2 130/30 track (a separate paper account).

Keys come only from ALPACA_V2_API_KEY / ALPACA_V2_SECRET_KEY. Short sales need whole shares, an
easy-to-borrow asset and a margin account. Orders never cross zero in one step: a position that has to
flip sides is closed first, and the new side opens on the next run (the open leg).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ShareOrder:
    symbol: str
    qty: int          # positive number of shares
    side: str         # buy | sell
    leg: str          # rebalance | close_leg | open_leg | retry
    current_qty: float
    target_qty: int


def keys_present() -> bool:
    return bool(os.environ.get("ALPACA_V2_API_KEY") and os.environ.get("ALPACA_V2_SECRET_KEY"))


def target_shares(weights: pd.Series, prices: pd.Series, equity: float) -> pd.Series:
    """Whole shares per name, rounded toward zero so gross exposure never exceeds the target."""
    q = (weights * equity / prices.reindex(weights.index)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return np.trunc(q).astype(int)


def plan_share_orders(target: pd.Series, current: dict[str, float], prices: pd.Series, equity: float,
                      rebalance: bool, min_trade_frac: float) -> list[ShareOrder]:
    """On a rebalance day trade every name toward its target (skipping tiny same-side changes).
    On other days only finish pending legs: open a side after a close, or retry a missing close.
    Never cross zero in one order."""
    out = []
    for sym in sorted(set(target.index[target != 0]) | {s for s, q in current.items() if q != 0}):
        tgt = int(target.get(sym, 0))
        cur = float(current.get(sym, 0.0))
        if cur != 0 and tgt != 0 and np.sign(cur) != np.sign(tgt):          # flip: close first
            out.append(ShareOrder(sym, int(abs(cur)), "sell" if cur > 0 else "buy", "close_leg", cur, tgt))
            continue
        delta = tgt - cur
        if delta == 0:
            continue
        if not rebalance:
            if cur == 0 and tgt != 0:
                leg = "open_leg"
            elif tgt == 0 and cur != 0:
                leg = "retry"
            else:
                continue                                                    # drift: leave it, as the backtest does
        else:
            leg = "rebalance"
            same_side = cur != 0 and tgt != 0
            if same_side and abs(delta) * float(prices.get(sym, 0.0)) < min_trade_frac * equity:
                continue
        qty = int(abs(round(delta)))
        if qty == 0:
            continue
        out.append(ShareOrder(sym, qty, "buy" if delta > 0 else "sell", leg, cur, tgt))
    return out


class WholeShareBroker:
    def __init__(self) -> None:
        from alpaca.trading.client import TradingClient

        self.client = TradingClient(os.environ["ALPACA_V2_API_KEY"], os.environ["ALPACA_V2_SECRET_KEY"], paper=True)

    def account(self) -> dict:
        a = self.client.get_account()
        return {"equity": float(a.equity), "long_mv": float(a.long_market_value or 0),
                "short_mv": float(a.short_market_value or 0), "shorting_enabled": bool(a.shorting_enabled),
                "multiplier": str(a.multiplier)}

    def positions(self) -> tuple[dict[str, float], dict[str, float]]:
        """(signed share quantity, signed market value) per symbol."""
        qty, mv = {}, {}
        for p in self.client.get_all_positions():
            sign = -1.0 if str(p.side).lower().endswith("short") else 1.0
            qty[p.symbol] = sign * abs(float(p.qty))
            mv[p.symbol] = float(p.market_value)
        return qty, mv

    def shortable(self, symbols: list[str]) -> dict[str, bool]:
        out = {}
        for s in symbols:
            try:
                a = self.client.get_asset(s)
                out[s] = bool(a.shortable and a.easy_to_borrow)
            except Exception:
                out[s] = False
        return out

    def cancel_open_orders(self) -> None:
        self.client.cancel_orders()

    def submit(self, orders: list[ShareOrder]) -> list[dict]:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        res = []
        for o in sorted(orders, key=lambda o: (o.leg != "close_leg", o.side == "buy")):  # closes, then sells, then buys
            row = {"symbol": o.symbol, "side": o.side, "qty": o.qty, "leg": o.leg,
                   "current_qty": o.current_qty, "target_qty": o.target_qty}
            try:
                r = self.client.submit_order(MarketOrderRequest(
                    symbol=o.symbol, qty=o.qty, side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                    time_in_force=TimeInForce.DAY))
                row.update(order_id=str(r.id), status=str(r.status), error="")
            except Exception as e:  # one rejection must not block the rest
                row.update(order_id="", status="rejected", error=str(e)[:200])
            res.append(row)
        return res

    def order_fill(self, order_id: str) -> float | None:
        o = self.client.get_order_by_id(order_id)
        return float(o.filled_avg_price) if o.filled_avg_price else None
