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
    assert set(reread.tickers) == set(panel.tickers)  # an unchanged cache is never rewritten


def test_end_does_not_truncate_the_cache(tmp_path, monkeypatch, panel):
    panel.to_long().to_parquet(tmp_path / "prices.parquet", index=False)
    monkeypatch.setattr(P, "download_yf", lambda *a, **k: panel)
    cut = panel.index[len(panel.index) // 2]
    out = P.load_prices(panel.tickers, "2015-01-01", tmp_path, end=cut, refresh=False)
    assert out.index[-1] == cut
    reread = P.Panel.from_long(pd.read_parquet(tmp_path / "prices.parquet"))
    assert reread.index[-1] == panel.index[-1]
    assert not list(tmp_path.glob("*.tmp"))
