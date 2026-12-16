"""Daily run of the frozen v2 130/30 paper track. Scheduled by .github/workflows/v2_paper.yml.

    python scripts/v2_paper.py            # shadow book; whole-share paper orders if ALPACA_V2_* keys are set
    python scripts/v2_paper.py --dry-run  # never place orders
    python scripts/v2_paper.py --force    # preview from the latest data, writes nothing
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

from quantlab.data.calendar import is_trading_day
from quantlab.v2.live import run


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not is_trading_day() and not a.force:
        print("Market closed today: nothing to do.")
        return 0
    out = run(dry_run=a.dry_run or a.force, require_today=not a.force)
    print(json.dumps({k: out[k] for k in ["date", "mode", "rebalanced", "next_rebalance_in", "targets",
                                          "gross_long", "gross_short", "beta", "orders"]}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
