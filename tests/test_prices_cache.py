import pandas as pd

from quantlab.data import prices as P


def test_cache_with_extra_tickers_is_subset(tmp_path, monkeypatch, panel):
    """A cache written by a larger universe must not add tickers to a smaller one."""
    (tmp_path / "prices.parquet").write_bytes(b"")
    panel.to_long().to_parquet(tmp_path / "prices.parquet", index=False)
    calls = []
    monkeypatch.setattr(P, "download_yf", lambda *a, **k: calls.append(a) or panel)
    out = P.load_prices(["SPY", "TLT"], "2015-01-01", tmp_path, refresh=False)
    assert out.tickers == ["SPY", "TLT"]
    assert not calls
    reread = P.Panel.from_long(pd.read_parquet(tmp_path / "prices.parquet"))
    assert set(reread.tickers) == {"SPY", "TLT"}
