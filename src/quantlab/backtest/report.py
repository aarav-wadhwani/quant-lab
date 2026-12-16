"""Performance tables and static charts for a backtest period."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.backtest.metrics import equity  # noqa: E402

# Validated categorical slots (light mode), assigned in fixed order.
COLORS = {"Strategy": "#257de0", "SPY": "#f47230", "Naive sleeve": "#00b894", "60/40": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

PCT = {"Total return", "CAGR", "Volatility", "Max drawdown", "Alpha vs SPY", "Tracking error",
       "Excess CAGR vs SPY", "Turnover (annual, one-way)", "Cost drag (annual)"}


def table_markdown(stats: dict[str, dict[str, float]]) -> str:
    names = list(stats)
    metrics = list(next(iter(stats.values())))
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for m in metrics:
        cells = []
        for n in names:
            v = stats[n].get(m)
            if v is None or pd.isna(v):
                cells.append("")
            elif m in PCT:
                cells.append(f"{v:.1%}")
            else:
                cells.append(f"{v:.2f}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(returns: dict[str, pd.Series], out_dir: Path, title: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    for name, r in returns.items():
        e = equity(r) * 100
        ax.plot(e.index, e, color=COLORS.get(name, INK2), lw=2 if name == "Strategy" else 1.5, label=name)
        ax.annotate(f"{name} {e.iloc[-1]:.0f}", (e.index[-1], e.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.set_title(f"{title}: growth of 100 (log scale, after costs)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    fig.tight_layout()
    p = out_dir / "equity.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    for name in ["Strategy", "SPY"]:
        if name in returns:
            e = equity(returns[name])
            dd = (e / e.cummax() - 1) * 100
            ax.plot(dd.index, dd, color=COLORS[name], lw=1.5, label=name)
    ax.set_title("Drawdown (%)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    fig.tight_layout()
    p = out_dir / "drawdown.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    if "Strategy" in returns and "SPY" in returns:
        fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
        for name in ["Strategy", "Naive sleeve"]:
            if name in returns:
                ex = (returns[name] - returns["SPY"]).rolling(252).sum() * 100
                ax.plot(ex.index, ex, color=COLORS[name], lw=1.5, label=name)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title("Rolling 1-year return minus SPY (percentage points)", loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _style(ax)
        fig.tight_layout()
        p = out_dir / "excess_vs_spy.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths
