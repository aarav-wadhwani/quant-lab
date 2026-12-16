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

## Result of the pre-registered run (2026-12-16): FAIL

Selected `base|lgbm|te3` (development IR 0.09; 19 of 20 trials had negative development IR, so the
selection rule picked noise). Validation: IR −0.54, Sharpe 0.59 vs SPY 0.64, PBO 0.52. Diagnosis:
the combined signal has development IC 0.059 (t 3.2) and the portfolios earn about +1% a year of
residual (beta-adjusted) return, but the low-risk signals push portfolio beta to the 0.9 floor and
the resulting beta drag (−1.2% a year in development, −0.8% in validation) cancels it. The
long-only constraint keeps about a third of the signal (transfer coefficient ≈ 0.36). No optimizer
fallbacks (1,706 of 1,706 rebalances solved optimally).

## Amendment 2 (committed before it was run; validation has already been seen)

The beta band was a design error: the label and signals are residual, so any active beta is
unintended market timing (Grinold and Kahn). Two arms, each the **same full 20-trial grid** as before
(5 combiners × 2 tracking-error budgets × 2 universes), no pruning:

- **Arm A, beta-neutral long-only:** beta to SPY in [0.98, 1.02]; everything else unchanged.
- **Arm B, 130/30 beta-neutral (research only):** beta in [0.98, 1.02]; short positions allowed in
  non-SPY ETFs, at most 10% per name and 30% in total; long side at most 130%; borrow cost 50 bps a
  year on short notional, charged daily in the simulation and in the optimizer objective. Not
  deployable as is: live trading uses fractional notional orders, which cannot be sold short.

Selection: the trial with the highest development IR among the 40 new trials. **Validation results
are informational only**, since validation has been seen. PBO and the deflated Sharpe ratio are
computed over **all 60 trials** run so far. Whatever wins is a candidate for forward paper trading,
which is the only remaining clean test, and only with the owner's approval.

## Forward paper test (committed 2026-12-16, before its first run)

The Amendment 2 selection `B|base|equal|te6` is frozen in `config/v2_paper.yaml` and runs daily via
`.github/workflows/v2_paper.yml`. Two forward-only records in `live/v2/`:
- **Shadow book** from the first scheduled run: logged targets replayed with the backtest's fill,
  cost and borrow rules.
- **Paper account**: a separate Alpaca paper account (whole-share DAY market orders after the close,
  shorts only in easy-to-borrow ETFs), once its keys are set. Production is untouched.

Rules fixed now:
1. No edits to the frozen config. Any change is a new strategy with a new start date.
2. Reviews at 12 and 24 months on the paper account (the shadow book if the account is not live).
   Success at 24 months: IR vs SPY above 0 with excess return above 0 after costs. With an
   expected IR of about 0.5, one year has a t-stat of only about 0.5, so 12 months can rule out
   failure, not confirm success.
3. Stop early if the record trails SPY by more than 10 percentage points, or if realized
   tracking error goes above 9% (1.5 times the 6% budget) over any trailing 63 sessions.
4. Moving to real money needs the owner's decision after the 24-month review, at the earliest.

## Amendment 3: forecast horizons of 1, 5 and 21 sessions (committed before any run)

Requested by the owner: compare a 1-day and a 21-day horizon with the existing 5-day one. Validation
and holdout have both been seen, so **every horizon result is informational**. Nothing here changes
production or the frozen paper track (both stay at 5 days).

What a horizon h changes, everywhere at once (h = 5 reproduces the existing results):

| Setting | Rule | h = 1 | h = 5 | h = 21 |
|---|---|---:|---:|---:|
| Label | open[t+1] to open[t+1+h] (v2: residual) | 1 | 5 | 21 |
| Label gap | h + 1 sessions | 2 | 6 | 22 |
| v2 rebalance | every h sessions | 1 | 5 | 21 |
| v2 alpha | 0.02 × residual vol × √h × score | √1 | √5 | √21 |
| v2 cost amortization | over 20 sessions, i.e. 20 / h rebalances | 20 | 4 | 0.95 |
| v2 refit of ridge, LightGBM, IC weights | every 20 sessions | 20 | 20 | 21 |
| Lab hurdle hold period | h sessions | 1 | 5 | 21 |
| Lab signal smoothing half-life | h sessions | 1 | 5 | 21 |
| Lab model refit | every 5 sessions (unchanged) | 5 | 5 | 5 |

The assumed IC stays 0.02 at every horizon (not re-estimated, to avoid fitting). The 21-day v2
refit is every rebalance (21 sessions), the nearest schedule to 20.

**v2 trials:** arms A and B, each the full 20-trial grid, at h = 1 and h = 21 (80 new trials, 140
in total). Reported per horizon: the best development trial, and the frozen configuration
`base|equal|te6` of each arm across all three horizons (the like-for-like comparison). PBO over all
140 trials.

**Model Lab:** every model, ensemble, rule and family rebuilt at h = 1 and h = 21, with a horizon
switch and a cross-horizon table. Choosing a horizon from these results is not allowed; a new
horizon for production would need its own forward paper test.

## Corrections 1 and 2: bug fixes (logged 2026-12-16, before any rerun)

Neither correction changes a strategy, a parameter, a gate or a selection. Both fix code that did
not do what this document says it does. Every affected result is rerun with the cached data used
the first time (no refresh), and the original outputs are kept beside the corrected ones.

**Correction 1: the dead-band left portfolios unbalanced.** In `backtest/engine.py`, a position
whose target moved by less than the dead-band kept its old weight while other positions traded to
new targets, and nothing rescaled the total. A backtest could therefore hold more or less than
100% with no financing charge. Measured on the naive sleeve: 102.4% invested on average as a full
portfolio (95% to 112%) and 112.5% when the Lab simulates the sleeve on its own (93% to 135%).
The live order planner (`live/broker_alpaca.py: plan_orders`) had the same flaw in dollar terms.
Fix, in both places: non-core positions follow the dead-band as before; the SPY core absorbs the
difference so weights always sum to its target total. If that would make the core negative, every
position trades to target that day. Reruns: production research backtest (LightGBM and ridge), the
production holdout, and the Model Lab at all three horizons. The original holdout report is kept
in `reports/holdout/original/`; the corrected one replaces it as the current result and is judged
on the same gates. This is a second run of the holdout, recorded here as such, and it may not be
used to change anything about the strategy.

**Correction 2: borrow charge in the v2 optimizer at other horizons.** The objective charged five
days of borrow per rebalance at every horizon instead of one rebalance interval (h sessions). The
simulation's daily borrow accounting was already correct. Fix: charge h days. At h = 5 nothing
changes, so the frozen paper track and every 5-day result are unaffected. Reruns: arm B at h = 1
and h = 21, the frozen horizon series, and the Amendment 3 comparison and PBO.

**Result of Corrections 1 and 2 (2026-12-16).** Holdout rerun: still FAIL on the same two gates
(information ratio -0.42 against the 0.3 required; Sharpe 0.98 below the naive sleeve). Excess
return vs SPY -1.4% a year, against -2.4% originally. Checking that change found a second
effect that is not a bug: PR #1's cache fix changed the order of tickers, which changes LightGBM's
random row subsampling. On identical data, row order alone moved the research excess return from
-1.56% to -1.97% a year, and Correction 1 then moved it to -2.12%. The original preference for LightGBM
over ridge is now within that noise. Production is not changed by these results. Correction 2 left
every 5-day result identical (checked to 0.0) and moved the 1-day and 21-day 130/30 trials slightly;
full figures in `reports/corrections/`.
