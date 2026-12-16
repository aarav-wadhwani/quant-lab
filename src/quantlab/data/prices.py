"""Daily adjusted OHLCV for the ETF universe.

Primary source is yfinance (split and dividend adjusted). Raw vendor data is cached
locally under data/raw and is never committed to the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["open", "high", "low", "close", "volume"]


@dataclass
class Panel:
    """Wide price panel: one DataFrame per field, index = sessions, columns = tickers."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def select(self, tickers: list[str]) -> Panel:
        return Panel(*(getattr(self, f)[tickers] for f in FIELDS))

    def truncate(self, end: pd.Timestamp) -> Panel:
        return Panel(*(getattr(self, f).loc[:end] for f in FIELDS))

    def to_long(self) -> pd.DataFrame:
        frames = {f: getattr(self, f).stack(future_stack=True) for f in FIELDS}
        out = pd.DataFrame(frames)
        out.index.names = ["date", "ticker"]
        return out.reset_index()

    @classmethod
    def from_long(cls, df: pd.DataFrame) -> Panel:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        wide = {f: df.pivot(index="date", columns="ticker", values=f).sort_index() for f in FIELDS}
        return cls(**wide)


def download_yf(tickers: list[str], start: str, end: str | None = None) -> Panel:
    import yfinance as yf

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="column", threads=True
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no data")
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    out = {}
    for f in FIELDS:
        frame = raw[f.capitalize()]
        if isinstance(frame, pd.Series):
            frame = frame.to_frame(tickers[0])
        out[f] = frame.reindex(columns=tickers).astype(float)
    panel = Panel(**out)
    return clean(panel)


def clean(panel: Panel) -> Panel:
    """Drop rows where every ticker is missing; blank out bad bars (non-positive prices)."""
    good_rows = panel.close.notna().any(axis=1)
    fields = {f: getattr(panel, f).loc[good_rows].copy() for f in FIELDS}
    bad = (fields["open"] <= 0) | (fields["close"] <= 0)
    for f in FIELDS:
        fields[f] = fields[f].mask(bad)
    return Panel(**fields)


def load_prices(
    tickers: list[str], start: str, cache_dir: str | Path, end: pd.Timestamp | None = None, refresh: bool = True
) -> Panel:
    """Load the cached panel and, if refresh, append any missing sessions from yfinance."""
    cache = Path(cache_dir) / "prices.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    panel, changed = None, False
    if cache.exists():
        panel = Panel.from_long(pd.read_parquet(cache))
        if set(tickers) - set(panel.tickers):
            panel = None  # universe grew: rebuild
        else:
            panel = panel.select(tickers)  # never let extra cached tickers leak into the universe
    if panel is None:
        panel, changed = download_yf(tickers, start), True
    elif refresh:
        changed = True
        # Re-pull a short overlap so late corrections and new dividends adjust history consistently.
        recent = download_yf(tickers, (panel.index[-1] - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
        ratio = (recent.close / panel.close.reindex(recent.index)).iloc[0]
        if np.nanmax(np.abs(ratio.to_numpy() - 1)) > 1e-4:
            panel = download_yf(tickers, start)  # adjustment factors changed: reload full history
        else:
            fields = {}
            for f in FIELDS:
                old = getattr(panel, f)
                fields[f] = pd.concat([old.loc[old.index < recent.index[0]], getattr(recent, f)])
            panel = Panel(**fields)
    if changed:
        # Write only new data, before any truncation, and atomically: a reader in another process never
        # sees a half-written file, and a call with `end` no longer cuts later sessions out of the cache.
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        panel.to_long().to_parquet(tmp, index=False)
        os.replace(tmp, cache)
    if end is not None:
        panel = panel.truncate(end)
    return panel


def append_alpaca_bar(panel: Panel, day: pd.Timestamp) -> Panel:
    """Fill a missing latest session from Alpaca daily bars (needs ALPACA_* keys).

    Used only when yfinance has not published the day's bar yet. Raw and adjusted prices agree on
    the newest session, and the next yfinance refresh replaces the row.
    """
    import os

    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    req = StockBarsRequest(
        symbol_or_symbols=panel.tickers, timeframe=TimeFrame.Day, start=day,
        end=day + pd.Timedelta(days=1), adjustment=Adjustment.ALL, feed=DataFeed.SIP,
    )
    df = client.get_stock_bars(req).df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    df = df[df["date"] == day]
    if df.empty or df["symbol"].nunique() < 0.9 * len(panel.tickers):
        raise RuntimeError(f"Alpaca returned bars for {df['symbol'].nunique()} of {len(panel.tickers)} tickers")
    fields = {}
    for f in FIELDS:
        row = df.set_index("symbol")[f].reindex(panel.tickers).astype(float)
        fields[f] = pd.concat([getattr(panel, f), pd.DataFrame([row.values], index=[day], columns=panel.tickers)])
    return Panel(**fields)
