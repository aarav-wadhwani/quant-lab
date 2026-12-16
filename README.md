# quant-lab

A daily walk-forward strategy on 23 liquid U.S. ETFs that tries to beat the S&P 500 without pretending.

Every evening after the close it pulls fresh prices and macro data, refits its models on a rolling two-year window, prices each ETF's expected return against the risk it brings, and queues paper orders for the next open on Alpaca. Results are logged to this repo daily and published to a dashboard:

**Dashboard:** https://aarav-wadhwani.github.io/quant-lab/

> Research project, not investment advice. Paper trading only.

## The idea

- **Portfolio:** 65% SPY core, always held, plus a 35% tactical sleeve picked by the model from sectors, Nasdaq and small caps, Treasuries and high yield, and commodities (gold, silver, copper, agriculture, oil, broad commodities). When nothing clears the hurdle, the sleeve's capital sits in SPY. The model only has to add value at the margin, so the realistic outcome is "SPY, plus or minus a little."
- **Honesty first:** fills at the next open (the backtest uses the same open-to-open returns the live account earns), costs on every trade, a dead-band against churn, a model-free baseline the model has to beat, a holdout that was run once against gates written down beforehand, and a live record that is never joined to backtest results.

## Where the design comes from

| Earlier work | What it became here |
|---|---|
| **Copper Scorecard, Macquarie Commodities and Global Markets.** A daily 0 to 100 conviction score for LME copper from eight signal families, per-family models, rolling time-series CV, VIF pruning, biweekly family re-weighting, delivered before the London open. | The model layer. Six signal families (momentum, volatility, volume, cross-asset, macro, curve), each with its own model, VIF pruning inside every training window, family weights reset every 10 sessions from trailing out-of-sample rank IC, blended into a **0 to 100 conviction score per ETF per day**. The daily report plays the role of the morning delivery. |
| **Livestock export nowcasts, Macquarie.** SARIMAX with weekly USDA shipments as an exogenous leading indicator; expanding-window backtests. | FRED series (10-year yield, 10y-2y slope, VIX) enter as **lagged exogenous indicators**, scaled by each ETF's exposure (beta to SPY, bond duration), plus a risk-on / risk-off regime. Publication lag is enforced and unit tested. |
| **Risk-based relative value pricing framework, Indago Capital.** Built to evaluate asset-based finance deals. (Methodology only; nothing deal-specific is used or described.) | Portfolio construction. Each ETF's expected return is **priced against its risk**: it must exceed a hurdle made of trading cost plus a charge for risk that overlaps the SPY core (higher in risk-off regimes). Candidates are ranked by edge per unit of risk and sized inverse-volatility under a 10% per-name cap. |

## Timeline of one trading day

| Time | Step |
|---|---|
| 22:00 UTC (after the close, EST or EDT) | GitHub Actions starts `daily.yml`; exits on market holidays |
| | Sync prices (yfinance) and FRED; build features using only data through today's close |
| | Refit every family model on the latest 504 sessions whose 5-day labels are already realized |
| | Re-weight families (every 10 sessions), compute conviction, price against risk, size the sleeve |
| | Write `reports/daily/<date>.md` and `live/latest.json`; log targets to `live/targets.csv` |
| | If Alpaca keys are configured: record yesterday's fills and slippage, then queue notional market orders for the next open |
| | Rebuild and deploy the dashboard; commit logs |

## Results

All numbers are after costs, with fills at the next open. Full tables and charts: [research](reports/research/), [holdout](reports/holdout/), [ridge variant](reports/research-ridge/).

**Holdout, 2023-07-03 to 2026-12-14: did not pass.** This window was first evaluated once, after every design choice was frozen. It was rerun once more on 2026-12-16 after two accounting bugs were fixed (Corrections 1 and 2 in the [pre-registration log](docs/research/preregistration.md)); nothing about the strategy changed. The original report is kept in [reports/holdout/original](reports/holdout/original/) and what moved, and why, is in [reports/corrections](reports/corrections/).

| | Strategy | Naive sleeve | SPY | 60/40 |
|---|---:|---:|---:|---:|
| CAGR | 14.6% | 15.0% | 16.0% | 10.7% |
| Sharpe | 0.98 | 1.17 | 1.04 | 1.09 |
| Max drawdown | -18.6% | -16.0% | -19.8% | -11.1% |
| Information ratio | -0.42 | -0.38 |  | -0.82 |
| Excess CAGR vs SPY | -1.4% | -1.0% | 0.0% | -5.3% |
| Cost drag (annual) | 0.5% | 0.0% | 0.0% | 0.0% |

- FAIL: Information ratio vs SPY > 0.3
- FAIL: Sharpe beats naive sleeve
- PASS: Max drawdown within SPY + 5%
- PASS: Tracking error < 6%

**Research period, 2010-01-04 to 2023-06-30** (the only data used for design decisions):

| | Strategy | Naive sleeve | SPY | 60/40 |
|---|---:|---:|---:|---:|
| CAGR | 10.6% | 10.6% | 12.7% | 9.0% |
| Sharpe | 0.74 | 0.79 | 0.80 | 0.95 |
| Max drawdown | -27.1% | -28.7% | -32.0% | -22.5% |
| Information ratio | -0.63 | -0.74 |  | -0.55 |
| Excess CAGR vs SPY | -2.1% | -2.1% | 0.0% | -3.8% |
| Cost drag (annual) | 0.7% | 0.0% | 0.0% | 0.0% |

What this says so far:

- **The model has not beaten SPY, before or after the holdout.** On the holdout it trailed SPY by 1.4% a year and also trailed the naive sleeve, so the signal is not yet adding value over plain diversification.
- **Diversifying away from SPY cost money in both periods.** Even the model-free naive sleeve lagged SPY (-2.1% and -1.0% a year), because U.S. large caps were the best asset in the universe for most of 2010 to 2026. A sleeve that holds bonds and commodities starts in a hole against that benchmark.
- **Turnover was the first thing to fix.** A 1-day horizon churned the sleeve at over 2,000% a year and lost 2.7% a year to costs. Moving to a 5-day label, smoothing the signal, and holding names while they stay in the top 12 cut cost drag to about 0.5% a year. LightGBM (refit every 5 sessions) was chosen over ridge (refit daily) on research data at Sharpe 0.78 vs 0.73. After Correction 1 and a change in training-row order that LightGBM's random subsampling is sensitive to, the same comparison is 0.74 vs 0.73, with ridge slightly ahead on excess return, so the original preference is within noise (see [Insights](https://aarav-wadhwani.github.io/quant-lab/insights.html#row-order)).
- **Drawdowns were shallower than SPY's** in both periods, which is the one consistent benefit so far.

The strategy is paper trading as an **experiment**. Changes from here are tested on research data only, and the live record on the dashboard is the real test.

## Methods and Insights

- [Methods](https://aarav-wadhwani.github.io/quant-lab/methods.html): a research report on the math behind every model, weight, cost, metric and overfitting control on the Lab.
- [Insights](https://aarav-wadhwani.github.io/quant-lab/insights.html): counterintuitive findings from the backtests and research, each with its period and source file. Rebuilt from committed results by `python scripts/insights.py`.

## Model Lab

**Interactive:** https://aarav-wadhwani.github.io/quant-lab/lab.html · static tables: [reports/lab](reports/lab/)

Eighteen strategies on identical inputs, so the only difference is the signal: five models (ridge, logistic, random forest, LightGBM, a small neural net), four signal-level ensembles (mean, rank average, IC-weighted stacking, trees), three no-learning rules (12-1 momentum, low volatility, 50-day trend), the six signal families on their own, the naive sleeve, SPY and 60/40. The page lets you:

- blend any of them with sliders, change the SPY core weight and the slippage, and switch between research, holdout and full periods; every metric recomputes in the browser
- compare Sharpe, Sortino, Calmar, drawdown, beta, information ratio, day and month win rates, trade win rate, profit factor, holding period, rank IC, hit rate and a deflated Sharpe ratio that accounts for how many strategies were tried
- see "what if" curves (Sharpe versus core weight, excess return versus trading cost, with the break-even cost), calendar-year excess returns, a correlation matrix of active returns, signal-decile calibration, IC by year, a block bootstrap of the excess return, and a risk-on / risk-off split
- press **Optimize on research** to fit blend weights on the research period and watch what happens on the holdout

Rebuild locally with `python scripts/model_lab.py run <model>` for each model, then `python scripts/model_lab.py build`. The `lab` workflow refreshes it every Saturday.

## Research v2: firm-style pipeline

How Hudson River Trading, IMC, Tower, Two Sigma, WorldQuant, DE Shaw and AQR build strategies, what of that transfers to daily ETFs, and what happened when it was built: **[docs/research/firm-methods.md](docs/research/firm-methods.md)**.

An 18-signal alpha library on residual returns, five combiners, a Ledoit-Wolf risk model and a convex tracking-error optimizer, evaluated under a [pre-registered protocol](docs/research/preregistration.md) with an automatic trial registry, PBO and the deflated Sharpe ratio (60 trials logged in `reports/v2`). The first pre-registered version failed; a disclosed beta-neutral 130/30 amendment held up on validation (IR 0.52) but lost to SPY on the holdout and is not deployable with fractional orders. Production is unchanged. The three frozen v2 portfolios are in the Model Lab under "Firm-style". The Lab and the v2 grid also cover **1-, 5- and 21-day horizons** (switch at the top of the Lab, cross-horizon table, report section 5).

```bash
pip install -e ".[research]"
python scripts/research_v2.py run --refresh   # pre-registered grid
python scripts/research_v2.py run --arm=A && python scripts/research_v2.py run --arm=B && python scripts/research_v2.py amend2
python scripts/research_v2.py freeze && python scripts/model_lab.py build
```

### Forward paper track (v2 130/30)

The Amendment 2 selection is frozen in `config/v2_paper.yaml` and runs every trading day in the `v2-paper` workflow, separate from production:
- a **shadow book** in `live/v2/` from the first scheduled run (logged targets replayed with the backtest's fill, cost and borrow rules);
- a **separate Alpaca paper account** with whole-share orders, once you add its keys. Shorts are restricted to easy-to-borrow ETFs, and a position never flips sides in one order.

Forward-test rules and stop rules are in the [pre-registration](docs/research/preregistration.md). Keys are separate from production:

```bash
gh secret set ALPACA_V2_API_KEY
gh secret set ALPACA_V2_SECRET_KEY
```

## Run it yourself

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                          # includes look-ahead and fill-timing tests
python scripts/backtest.py --period research       # 2010 to mid-2023
python scripts/daily_run.py --dry-run              # today's targets, no orders
python scripts/build_site.py                       # dashboard into site/
```

Market data is cached in `data/raw/` and is not committed.

### Paper trading on Alpaca

1. Create a free Alpaca account and generate **paper trading** API keys.
2. Add them as repository secrets (these values never leave your machine and GitHub):
   ```bash
   gh secret set ALPACA_API_KEY
   gh secret set ALPACA_SECRET_KEY
   ```
   `FRED_API_KEY` is optional; without it, data comes from FRED's public CSV endpoint.
3. The `daily` workflow runs on weekdays at 22:00 UTC. With no keys it still runs as a dry run and keeps a forward-only **shadow book** from the logged targets.
4. To test by hand: Actions, `daily`, Run workflow (dry run is the default).

## Layout

```
config/default.yaml          every parameter, including the holdout gates
src/quantlab/data/           prices (yfinance), FRED macro with publication lag, NYSE calendar
src/quantlab/features/       signal families, labels, regime
src/quantlab/model/          walk-forward engine, scorecard, risk-based pricing and sizing
src/quantlab/backtest/       simulator (next-open fills, costs, dead-band), metrics, benchmarks, charts
src/quantlab/live/           Alpaca paper broker and the daily runner
scripts/                     backtest.py, daily_run.py, build_site.py
reports/                     research and holdout backtests, daily reports
live/                        forward-only logs: targets, conviction, orders, fills, NAV
site/                        GitHub Pages dashboard
```

## Known limitations

- yfinance is an unofficial source; adjusted history can be revised, and the day's bar is sometimes late. The cache reloads full history when adjustments change; the daily run waits up to 30 minutes for the bar, then falls back to Alpaca daily bars (when keys are set), and otherwise skips the day rather than trade on stale data.
- The Alpaca order path (notional DAY orders queued after the close for the next open) has not yet been exercised against a paper account. `live/orders.csv` records status and slippage versus the official open.
- Sharpe and Sortino use a zero risk-free rate; uninvested cash earns nothing in the simulator.
- The live run warms its family weights over the last 320 sessions, so its re-weighting schedule is not phase-aligned with the long backtest.
- Commodity ETFs (USO, DBA, CPER) carry roll costs and structural breaks that price data alone does not explain.
