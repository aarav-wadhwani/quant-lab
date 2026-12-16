# Corrections 1 and 2 (2026-12-16)

Logged in `docs/research/preregistration.md` before any rerun.

1. **Dead-band balance.** Positions inside the 2% dead-band kept their old weights while others traded, and nothing rescaled the total, so backtests could hold more or less than 100% with no financing charge. The SPY core now absorbs the difference (backtest engine and live order planner).
2. **v2 borrow horizon.** The v2 optimizer charged five days of borrow per rebalance at every horizon; it now charges the h days a short is held. Only the 1-day and 21-day 130/30 trials change.

## Files

- `attribution.json`: production research and holdout under three settings: as published; today's code with the old engine on the same data; and corrected. Separates the bug fix from a second effect found while checking it (below).
- `lab_correction1_effect.csv`: every Model Lab strategy at 65% core, before and after Correction 1, on identical signals and data. This isolates the fix exactly.
- `published_research.json`, `published_research-ridge.json`: the original research summaries.

## What moved

| Production (LightGBM) | Published | Today's code, old engine | Corrected |
|---|---:|---:|---:|
| Research excess vs SPY | -1.56% | -1.97% | -2.12% |
| Holdout excess vs SPY | -2.38% | -1.16% | -1.42% |
| Naive sleeve, research | -1.44% | -1.44% | -2.09% |

The middle column differs from the first only because a cache fix in PR #1 changed the order of tickers, and therefore of training rows. LightGBM subsamples rows at random with a fixed seed, so a new row order acts like a new seed. The naive sleeve (no model) matches to every digit and ridge (no randomness) to twelve decimal places, which rules out any data or feature difference. The holdout column also has one fewer session (the cache ends 2026-12-14).

The bug fix itself (middle to right) made results slightly worse for the model and clearly worse for the naive sleeve, which had been running about 103% invested on average and up to 112%.
