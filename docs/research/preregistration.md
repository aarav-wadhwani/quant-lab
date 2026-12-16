# Pre-registration: firm-style pipeline (research v2)

Written and committed **before** any v2 signal, combiner or portfolio was computed. Every trial run
is logged automatically to `reports/v2/trials.csv`; the deflated Sharpe ratio and the probability of
backtest overfitting use that full log.

## Data periods

| Period | Dates | Use |
|---|---|---|
| Development | 2010-01-01 to 2017-12-31 | Choose among the pre-listed configurations |
| Validation | 2018-01-01 to 2023-06-30 | One pass/fail check of the chosen configuration |
| Holdout | 2023-07-01 onward | **Already seen** (it was spent on 2026-12-15 and the Model Lab has shown holdout numbers for many strategies). Reported for information only; no decision uses it |

## Disclosures

Before writing this file I had already seen: (a) the Model Lab, where 12-1 momentum, 50-day trend and
low volatility looked good in some periods; (b) a research-period test of volatility targeting on SPY;
(c) the literature on carry. Momentum, trend, low volatility and carry are included below because the
published literature supports them, not because of those results; the risk of contamination is noted.

## Universe

- **base**: the 23 production ETFs.
- **broad**: base plus 30 liquid ETFs with history before 2008 (international and single-country equity,
  credit, TIPS, short Treasuries, EM debt, currencies, REITs, miners, biotech, banks, homebuilders,
  value and growth, mid caps, base metals, oil, semiconductors). Purpose: breadth
  (fundamental law, IR ≈ IC × √breadth × TC).

## Label

Five-session forward **residual** return, open[t+1] to open[t+6], minus beta × SPY's return over the
same window (beta from the trailing 252 sessions). Diagnostics also report 1- and 21-session IC.

## Signals (signs fixed in advance from the literature; none are fitted)

| # | Signal | Definition (higher = more bullish) | Source |
|---|---|---|---|
| 1 | tsmom_1m | 21-day return / 63-day vol | Moskowitz, Ooi, Pedersen (2012) |
| 2 | tsmom_3m | 63-day return / 63-day vol | same |
| 3 | tsmom_12m | 252-day return / 252-day vol | same |
| 4 | xsmom_12_1 | 12-month return skipping the last month | Asness, Moskowitz, Pedersen (2013) |
| 5 | resid_mom_12_1 | 12-1 month residual return / residual vol | Blitz, Huij, Martens (2011) |
| 6 | trend_ma | 50-day average / 200-day average - 1 | trend following (Hurst, Ooi, Pedersen) |
| 7 | high_52w | price / 252-day high | George and Hwang (2004) |
| 8 | resid_rev_5 | minus 5-day residual return / residual vol | Lehmann (1990); Avellaneda and Lee (2010) |
| 9 | sscore_60 | minus z-score of the 60-day cumulative residual | Avellaneda and Lee (2010) |
| 10 | low_vol | minus 63-day vol | Ang et al. (2006); Frazzini and Pedersen (2014) |
| 11 | bab | minus 252-day beta to SPY | Frazzini and Pedersen (2014) |
| 12 | lottery | minus max daily return over 21 days | Bali, Cakici, Whitelaw (2011) |
| 13 | idio_vol | minus 63-day residual vol | Ang et al. (2006) |
| 14 | carry | bonds: yield minus 3-month bill plus roll-down; equities: trailing dividend yield; currencies: foreign minus US short rate; z-scored within asset class | Koijen, Moskowitz, Pedersen, Vrugt (2018) |
| 15 | seasonal | average return in the same calendar month over the prior 1 to 10 years | Heston and Sadka (2008) |
| 16 | volume_shock | 21-day log volume vs 252-day average | Gervais, Kaniel, Mingelgrin (2001) |
| 17 | value_5y | minus 5-year return (skipping the last year) | Asness, Moskowitz, Pedersen (2013) |
| 18 | neg_skew | minus 63-day return skewness | Amaya et al. (2015) |

Each signal is winsorized and z-scored across the eligible universe every day.

## Combiners

1. **equal**: average of all 18 z-scores (the baseline every other combiner must beat on development).
2. **category**: average within six categories (momentum and trend, reversal, low risk, carry, seasonality and volume, value and skew), then across categories.
3. **ic_weighted**: weights proportional to positive trailing 504-session IC, shrunk 50% toward equal, refreshed every 21 sessions using realized labels only.
4. **ridge**: pooled ridge regression of the label on the 18 z-scores, trailing 756 sessions, refit every 21 sessions.
5. **lgbm**: LightGBM on the same inputs and schedule.

## Portfolio construction (same for every trial)

- Forecast: alpha_i = 0.02 × residual vol_i (5-day) × combined score_i (Grinold and Kahn).
- Risk: Ledoit-Wolf covariance of the trailing 252 daily returns.
- Optimizer (convex, Clarabel): maximize alpha·w minus trading cost·|Δw|, subject to long-only, fully
  invested, per-name cap 20% (SPY uncapped), beta to SPY in [0.9, 1.1], and tracking error vs SPY
  at most the budget. Rebalance every 5 sessions; weights drift in between.
- Costs: 5 bps slippage plus per-ETF half-spread on every traded dollar; fills at the next open.

## Trial grid (20 trials)

5 combiners × 2 tracking-error budgets (3%, 6%) × 2 universes (base, broad).

## Selection rule and gates

- Choose the trial with the highest **development** information ratio vs SPY after costs.
- On **validation**, it passes only if all hold:
  1. information ratio vs SPY > 0.2
  2. Sharpe ratio ≥ SPY's Sharpe ratio
  3. max drawdown no worse than SPY's by more than 5 points
  4. probability of backtest overfitting (CSCV, S = 16, over all 20 trials, development plus validation) < 0.5
- Reported but not gated: deflated Sharpe ratio, 6-factor alpha t-stat (over 5.5 validation years an IR of 0.5
  only implies t ≈ 1.2, so t > 2 is not a realistic gate).
- Passing makes the configuration a **candidate** for production. Switching production needs the
  owner's approval and stays paper-only.

## Amendment 1 (committed before any v2 signal or portfolio was computed)

The objective as first written subtracts the full one-way trading cost at every 5-session rebalance.
With IC ≈ 0.02 the 5-session alpha of a one-sigma score is about 4 to 5 bps, smaller than one-way
cost (5 bps slippage plus half-spread), so the optimizer would never leave SPY. Most of the signals
(momentum, trend, carry, low risk) persist for months, so the standard practice (Grinold and Kahn,
ch. 16) is to amortize the cost over the expected holding period. The objective becomes

    maximize  alpha·w  −  (cost / 4) · |Δw|

i.e. cost spread over an assumed 20-session (4-rebalance) hold. Simulated returns still pay the
full cost on every traded dollar; only the optimizer's penalty changes. Nothing else is altered.
