# What top quant firms do, and what transfers to a daily ETF strategy

Research v2 of quant-lab. Protocol: [preregistration.md](preregistration.md). Every trial is in
[reports/v2](../../reports/v2/).

## 1. What these firms actually do

Only public sources are used here. Anything about a firm's internals is marked as inferred.

| Firm | Core business (public) | Horizon | Transfers to daily ETFs? |
|---|---|---|---|
| **Hudson River Trading** | Electronic market making and short-term prediction across equities, futures, options and FX. Large GPU cluster for deep learning on market data. Its research blog argues that simple linear models often match complex networks ([HRT Beat](https://www.hudsonrivertrading.com/hrtbeat/trading-machine-learning/)) | Microseconds to days | **The process transfers, the edge does not.** Their edge comes from order-book data, colocation and exchange rebates, none of which exist on daily bars. What transfers: a simple-model baseline that a complex model must beat, and one shared research platform. |
| **IMC, Optiver** | Options and ETF market making. They price volatility and earn the bid-ask spread, hedging inventory risk in real time | Sub-second to days | **No.** Market making needs quoting infrastructure and exchange membership. What transfers: price every position against its risk (already in this repo's Indago-style hurdle) and hedge exposures you don't mean to hold (here, beta). |
| **Tower Research** | Low-latency trading. Publicly said to be converging with hedge funds toward slower, higher-capacity signals ([Tower / FT](https://tower-research.com/hedge-funds-and-high-frequency-traders-are-converging/)) | Microseconds, moving toward days and weeks | **Partly.** The move toward medium frequency is exactly the space this project works in. |
| **Two Sigma** | Systematic multi-asset investing. Thousands of data sources, ML-heavy, a "start with a hypothesis" scientific method ([twosigma.com](https://www.twosigma.com/)) | Days to months | **Yes, the method transfers:** hypothesis-driven signals, a feature library, and strict out-of-sample testing. The data moat does not. |
| **WorldQuant** (the "alpha factory") | Thousands of weak formulaic alphas, average pairwise correlation about 16%, holding periods of about 0.6 to 6.4 days, combined into one book ([Kakushadze, 101 Formulaic Alphas](https://arxiv.org/abs/1601.00991)) | Days | **Yes.** Built here as an 18-signal library. |
| **DE Shaw** / statistical arbitrage | Residual mean reversion after removing factor exposure. ETF-based residuals earned a Sharpe of about 1.1 in 1997 to 2007, decaying after 2003 ([Avellaneda and Lee](https://math.nyu.edu/inmemoriam/avellaneda/AvellanedaLeeStatArb20090616.pdf)) | Days to weeks | **Yes, tested.** Residual returns and the s-score are built in. Reversal did not work on liquid ETFs from 2010 to 2017. |
| **AQR, Man AHL** (CTAs and risk premia) | Time-series momentum on 58 futures ([Moskowitz, Ooi, Pedersen](https://docs.lhpedersen.com/TimeSeriesMomentum.pdf)), carry across asset classes with a diversified Sharpe of about 1.1 to 1.2 ([Koijen et al., Carry](https://pages.stern.nyu.edu/~lpederse/papers/Carry.pdf)), betting against beta | Weeks to months | **Yes.** These are the strongest signals here, except carry (see below). |
| **Everyone** | Grinold-Kahn portfolio construction: alpha = IC × volatility × score, a risk model, an optimizer with costs and a tracking-error budget ([fundamental law](https://people.duke.edu/~charvey/Teaching/BA491_2005/Transfer_coefficient.pdf)). Backtest-overfitting controls ([PBO via CSCV](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf), deflated Sharpe ratio) | | **Yes. Built.** |

## 2. What was built (`src/quantlab/v2/`)

- **Breadth.** 30 more ETFs (international, credit, TIPS, currencies, REITs, industries), each checked to have history before 2008. Effective independent bets on residual returns rose from 9.7 to 12.8.
- **Alpha library.** 18 formulaic signals with signs fixed from the literature: time-series and cross-sectional momentum, residual momentum, trend, 52-week high, residual reversal, s-score, low volatility, betting against beta, lottery, idiosyncratic volatility, carry (from the FRED yield curve, dividends and short rates), seasonality, volume shock, 5-year value, skewness. All z-scored cross-sectionally.
- **Residual label.** The 5-day forward return minus beta × SPY, as in stat-arb practice.
- **Combiners.** Equal weight, category-balanced, IC-weighted with shrinkage, pooled ridge, LightGBM.
- **Risk model and optimizer.** Ledoit-Wolf covariance. A convex optimizer (cvxpy/Clarabel) maximizes alpha minus amortized cost, subject to a tracking-error budget, a beta band, a 20% per-name cap, and long-only or 130/30 limits.
- **Governance.** Pre-registration committed before results, an automatic trial registry, PBO over all 60 trials, deflated Sharpe, and 6-factor alpha.
- **Fix.** The price cache no longer leaks extra tickers into a smaller universe (with a test).

## 3. Results

Development 2010 to 2017 (selection); validation 2018 to mid-2023; holdout mid-2023 onward,
already seen and for information only.

**Signals (development IC on the 5-day residual return).**

| Works (t > 2.5) | Weak or wrong sign |
|---|---|
| low volatility 0.064 · lottery 0.059 · residual momentum 0.059 · idiosyncratic vol 0.055 · BAB 0.050 · 12-month TSMOM 0.043 · 52-week high 0.042 · 12-1 momentum 0.041 | reversal, s-score, carry, seasonality, 5-year value (all ≈ 0 or negative) |

The combined equal-weight score has IC 0.059 (t 3.2). A frictionless long-short version earns
about +9% a year at IR 0.77.

**Pre-registered run (20 trials): FAIL.** Long-only with beta allowed in [0.9, 1.1]. The pick
(LightGBM) went from development IR 0.09 to validation IR −0.54; PBO was 0.52. The cause is beta
drag: the low-risk signals push beta to the 0.9 floor, which costs 1.2% a year in a bull market and
cancels the +1.0% a year of residual alpha.

**Amendment 2 (40 trials, beta held at 1, committed before running).**

| Frozen portfolio | Dev IR | Val IR | Val excess | Val Sharpe (SPY 0.64) | Holdout IR (seen) |
|---|---:|---:|---:|---:|---:|
| 130/30, beta 1, equal-weight (selected on dev) | 0.50 | **0.52** | +3.4%/yr | 0.78 | −0.19 |
| Long-only, beta 1, equal-weight | 0.22 | 0.07 | +0.2%/yr | 0.64 | +0.22 |
| Pre-registered pick (failed) | 0.09 | −0.54 | −1.4%/yr | 0.59 | −0.28 |

PBO over all 60 trials: 0.15. Deflated Sharpe of the selection: 0.14 (development) and 0.40 (validation).

## 4. What this means

1. **The edge is in shorting, not stock-picking.** Only the 130/30 arm carried the signal through to returns. Long-only portfolios keep about a third of the information (transfer coefficient ≈ 0.36), as Grinold and Kahn predict. The deployable long-only version is roughly SPY.
2. **Simple beats complex.** Equal weight beat LightGBM or ridge in 22 of 24 matched comparisons (same arm, universe and budget) on development IR. This is consistent with HRT's own writing and with the 1/N literature.
3. **More ETFs made things worse.** The base universe beat the broad one in 26 of 30 matched comparisons, on both development and validation IR. The extra ETFs add correlated noise and higher costs faster than they add independent bets.
4. **Carry and reversal did not survive** at the ETF level, using free data. Carry from the curve and dividends is a weak version of the futures-based carry in the papers.
5. **Honest status.** The 130/30 result passed out of sample once (validation), was selected without looking at it, and has a low PBO. It also lost to SPY on the holdout, its 6-factor alpha is not significant (it mostly harvests known premia), and it cannot be traded with the current fractional notional orders. It is a **research candidate**, not a production change. The clean next test is forward paper trading with whole-share orders, if the owner approves.

Note: `scripts/research_v2.py` assigns daily returns to the month of the decision date when it computes 6-factor alpha. The Lab uses the month the return is realized. This shifts t-stats slightly but not any conclusion.

## 5. Horizons: 1, 5 and 21 sessions (Amendment 3, informational)

Every Lab strategy was rebuilt at each horizon: models retrained on that label, with the cost hurdle and
signal smoothing set to the same horizon. The v2 grid was rerun at each horizon (140 trials in total,
PBO 0.10). Figures below include Corrections 1 and 2 (see `reports/corrections`). Validation and holdout had already been seen, so none of this selects anything.
Production and the paper track stay at 5 days.

**Model Lab, 20 strategies at a 65% SPY core** (excluding SPY, 60/40 and the naive sleeve):

| Horizon | Best research Sharpe | Best holdout Sharpe | Median turnover / yr (models and families) | Median cost drag / yr |
|---|---:|---:|---:|---:|
| 1 day | 3 of 20 | 0 of 20 | 18.8× | 1.15% |
| 5 days | 3 of 20 | 1 of 20 | 10.5× | 0.66% |
| 21 days | **14 of 20** | **19 of 20** | 3.5× | 0.22% |

The longer horizon wins mostly by trading less: the signals are slow (momentum, low risk), so a
1-day label pays daily costs for information that changes monthly. The longer horizon still doesn't
make the sleeve beat SPY: 2 of 20 strategies have positive research excess return at 21 days,
against 3 of 20 at 1 day.

**v2, frozen configuration (base universe, equal weight, 6% tracking-error budget):**

| Arm | Horizon | Dev IR | Validation IR | Holdout IR (seen) | Turnover / yr |
|---|---|---:|---:|---:|---:|
| 130/30, beta 1 | 1 day | 0.28 | 0.55 | −0.34 | 10.6× |
| 130/30, beta 1 | 5 days | 0.50 | 0.52 | −0.19 | 3.5× |
| 130/30, beta 1 | 21 days | **0.52** | **0.68** | **+0.20** | 1.3× |
| Long-only, beta 1 | 1 day | −0.19 | −0.00 | +0.09 | 5.9× |
| Long-only, beta 1 | 5 days | 0.22 | 0.07 | +0.22 | 1.3× |
| Long-only, beta 1 | 21 days | −0.45 | 0.39 | +0.68 | 0.3× |

The 21-day 130/30 is the only v2 portfolio with a positive IR in all three periods, and after
Correction 2 it also edges out the 5-day version on development data (0.52 vs 0.50). That does not
change the paper track: Amendment 3 says no horizon may be chosen from these results, because
validation and holdout had already been seen. (An earlier version of this section said the paper
track stays at 5 days because development favoured 5 days; that was the wrong reason.) Judging the
21-day version fairly would need its own forward test.
