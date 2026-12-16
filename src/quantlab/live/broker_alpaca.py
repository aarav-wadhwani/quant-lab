"""Thin wrapper over alpaca-py for the paper account.

Keys come only from environment variables (GitHub Actions secrets). Orders are notional market
orders with time-in-force DAY, submitted after the close. The expectation, NOT YET VERIFIED against a
live paper account, is that Alpaca queues them for the next session's open (the fill the backtest
assumes) and that OPG would reject notional orders. Check `live/orders.csv` after the first paper
run: `status` shows rejections and `slippage_bps` shows fill price versus the official open.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd


@dataclass
class Order:
    symbol: str
    side: str            # buy | sell | close
    notional: float      # dollars; ignored for close
    target_weight: float
    current_weight: float


def keys_present() -> bool:
    return bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))


class AlpacaBroker:
    def __init__(self) -> None:
        from alpaca.trading.client import TradingClient

        self.client = TradingClient(
            os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=True
        )

    def equity(self) -> float:
        return float(self.client.get_account().equity)

    def positions(self) -> dict[str, float]:
        return {p.symbol: float(p.market_value) for p in self.client.get_all_positions()}

    def open_orders(self) -> list:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        return self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))

    def cancel_open_orders(self) -> None:
        self.client.cancel_orders()

    def submit(self, orders: list[Order]) -> list[dict]:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        out = []
        for o in sorted(orders, key=lambda o: o.side == "buy"):  # sells first
            try:
                if o.side == "close":
                    r = self.client.close_position(o.symbol)
                else:
                    r = self.client.submit_order(MarketOrderRequest(
                        symbol=o.symbol,
                        notional=round(o.notional, 2),
                        side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                        time_in_force=TimeInForce.DAY,
                    ))
                out.append({"symbol": o.symbol, "side": o.side, "notional": round(o.notional, 2),
                            "order_id": str(r.id), "status": str(r.status), "error": ""})
            except Exception as e:  # keep going: one rejected order should not block the rest
                out.append({"symbol": o.symbol, "side": o.side, "notional": round(o.notional, 2),
                            "order_id": "", "status": "rejected", "error": str(e)[:200]})
        return out

    def order_fill(self, order_id: str) -> tuple[float | None, float | None]:
        o = self.client.get_order_by_id(order_id)
        price = float(o.filled_avg_price) if o.filled_avg_price else None
        qty = float(o.filled_qty) if o.filled_qty else None
        return price, qty


def plan_orders(target: pd.Series, positions: dict[str, float], equity: float, deadband: float,
                min_notional: float = 1.0, core: str = "SPY") -> list[Order]:
    """Turn target weights into orders, applying the same dead-band as the backtest.

    Non-core names follow the dead-band. The core then takes whatever keeps the book at its target
    total (Correction 1), so skipped trades cannot leave the account over- or under-invested. If the
    core would go negative, every name trades to target.
    """
    syms = sorted(set(target.index[target > 0]) | set(positions) | {core})
    tw = {s: float(target.get(s, 0.0)) for s in syms}
    mv = {s: float(positions.get(s, 0.0)) for s in syms}
    new = {}
    for s in syms:
        if s == core:
            continue
        delta = tw[s] * equity - mv[s]
        skip = tw[s] > 0 and (abs(delta) / equity <= deadband or abs(delta) < min_notional)
        new[s] = mv[s] if skip else tw[s] * equity
    traded_any = any(abs(new[s] - mv[s]) >= min_notional for s in new)
    core_new = sum(tw.values()) * equity - sum(new.values())
    if core_new < 0:
        new = {s: tw[s] * equity for s in new}
        core_new = tw[core] * equity
        traded_any = True
    core_delta = core_new - mv[core]
    if not traded_any and (abs(core_delta) / equity <= deadband):
        core_new = mv[core]  # nothing else trades: leave the core alone, as the backtest does
    new[core] = core_new
    orders = []
    for s in syms:
        cw = mv[s] / equity if equity > 0 else 0.0
        if tw[s] == 0 and mv[s] != 0:
            orders.append(Order(s, "close", abs(mv[s]), 0.0, cw))
            continue
        delta = new[s] - mv[s]
        if abs(delta) < min_notional:
            continue
        orders.append(Order(s, "buy" if delta > 0 else "sell", abs(delta), tw[s], cw))
    return orders
