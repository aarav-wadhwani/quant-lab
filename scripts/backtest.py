"""Walk-forward backtest against SPY, 60/40, and a naive (model-free) sleeve.

    python scripts/backtest.py --period research          # 2010 to mid-2023, used for all tuning
    python scripts/backtest.py --period holdout           # run ONCE; refuses to run again without --force
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

import pandas as pd

from quantlab.backtest import benchmarks as B
from quantlab.backtest.engine import simulate
from quantlab.backtest.metrics import summary
from quantlab.backtest.report import charts, table_markdown
from quantlab.config import ROOT, load_config, sleeve_universe
from quantlab.features.registry import hold_returns
from quantlab.model.pricing import trade_cost
from quantlab.pipeline import load_inputs, run_model


def gate_check(s: dict, spy: dict, naive: dict, gates: dict) -> dict[str, bool]:
    return {
        f"Information ratio vs SPY > {gates['min_information_ratio']}": s["Information ratio"] > gates["min_information_ratio"],
        "Sharpe beats naive sleeve": (s["Sharpe"] > naive["Sharpe"]) if gates["beat_naive_sharpe"] else True,
        f"Max drawdown within SPY + {gates['max_drawdown_slack']:.0%}": s["Max drawdown"] >= spy["Max drawdown"] - gates["max_drawdown_slack"],
        f"Tracking error < {gates['max_tracking_error']:.0%}": s["Tracking error"] < gates["max_tracking_error"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["research", "holdout"], default="research")
    ap.add_argument("--model", choices=["ridge", "lgbm"])
    ap.add_argument("--retrain-every", type=int)
    ap.add_argument("--config")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["kind"] = args.model
    if args.retrain_every:
        cfg["model"]["retrain_every"] = args.retrain_every
    ev = cfg["evaluation"]
    out_dir = ROOT / "reports" / (args.period + (f"-{args.tag}" if args.tag else ""))
    marker = ROOT / "reports" / "holdout" / "RUN_ONCE.json"
    if args.period == "holdout" and marker.exists() and not args.force:
        print(f"Holdout already evaluated ({marker}). It is a one-shot test; pass --force only if you accept that.")
        return 1

    panel, fs, y = load_inputs(cfg, refresh=not args.no_refresh)
    if args.period == "research":
        start, end = pd.Timestamp(ev["research_start"]), pd.Timestamp(ev["research_end"])
    else:
        start, end = pd.Timestamp(ev["holdout_start"]), panel.index[-1]
    sessions = panel.index
    warm_start = sessions[max(0, sessions.searchsorted(start) - 260)]

    print(f"Walk-forward {cfg['model']['kind']} from {warm_start.date()} (evaluating {start.date()} to {end.date()})")
    run = run_model(panel, fs, y, cfg, warm_start, end, verbose=True)

    hr = hold_returns(panel)
    tickers = list(panel.tickers)
    cost = trade_cost(cfg, tickers)
    band = cfg["costs"]["deadband"]
    targets = run.targets.reindex(columns=tickers).fillna(0.0)
    targets = targets[(targets.index >= start) & (targets.index <= end)]
    idx = targets.index
    sleeve = sleeve_universe(cfg)

    sims = {
        "Strategy": simulate(targets, hr, cost, band),
        "Naive sleeve": simulate(B.naive_sleeve(idx, tickers, fs, cfg, sleeve), hr, cost, band),
        "SPY": simulate(B.buy_and_hold(idx, tickers, "SPY"), hr, cost, band),
        "60/40": simulate(B.sixty_forty(idx, tickers), hr, cost, band),
    }
    spy_r = sims["SPY"].returns
    stats = {n: summary(s.returns, spy_r, s.turnover, s.costs) for n, s in sims.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stats).to_csv(out_dir / "performance.csv")
    charts({n: s.returns for n, s in sims.items()}, out_dir, args.period.capitalize())
    run.wf.weights_history.loc[start:end].to_csv(out_dir / "family_weights.csv")
    run.wf.conviction.loc[start:end].unstack().to_csv(out_dir / "conviction.csv")
    sims["Strategy"].weights.to_csv(out_dir / "weights.csv")
    pd.DataFrame({n: s.returns for n, s in sims.items()}).to_csv(out_dir / "returns.csv")

    gates = gate_check(stats["Strategy"], stats["SPY"], stats["Naive sleeve"], ev["gates"])
    fw = run.wf.weights_history.loc[start:end].mean().sort_values(ascending=False)
    md = [
        f"# {args.period.capitalize()} backtest",
        "",
        f"Period: {idx[0].date()} to {idx[-1].date()} ({len(sims['Strategy'].returns)} sessions). "
        f"Model: {cfg['model']['kind']}, {cfg['model']['train_window']}-day rolling window, refit every "
        f"{cfg['model']['retrain_every']} day(s). Portfolio: {cfg['portfolio']['core_weight']:.0%} SPY core plus "
        f"{cfg['portfolio']['sleeve_weight']:.0%} tactical sleeve. Fills at next open; costs "
        f"{cfg['costs']['slippage_bps']:.0f} bps slippage plus half-spread per trade; {band:.0%} dead-band.",
        "",
        "Generated by `scripts/backtest.py` on " + datetime.now(UTC).strftime("%Y-%m-%d") + ". Backtest results, not live performance.",
        "",
        table_markdown(stats),
        "",
        "## Gates (fixed before the holdout was run)",
        "",
        *[f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in gates.items()],
        "",
        f"**Overall: {'PASS' if all(gates.values()) else 'FAIL'}**" + (" (gates are only binding on the holdout)" if args.period == "research" else ""),
        "",
        "## Average family weights",
        "",
        "| Family | Weight |",
        "|---|---:|",
        *[f"| {f} | {w:.2f} |" for f, w in fw.items()],
        "",
        "![Equity](equity.png)",
        "",
        "![Drawdown](drawdown.png)",
        "",
        "![Excess vs SPY](excess_vs_spy.png)",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(md))
    summary_json = {"period": args.period, "start": str(idx[0].date()), "end": str(idx[-1].date()),
                    "stats": stats, "gates": gates, "passed": all(gates.values())}
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2))
    if args.period == "holdout" and not args.tag:
        marker.write_text(json.dumps({"run_at": datetime.now(UTC).isoformat(), "passed": all(gates.values())}))
    print(table_markdown(stats))
    print("\n".join(f"{'PASS' if ok else 'FAIL'}: {k}" for k, ok in gates.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
